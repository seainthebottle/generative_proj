"""급변 점수 살펴보기: 환자 목록에서 한 명을 고르면 그 환자의 ICU 입실 전체를 한 시간축에 보여 준다.

    python -m ventflow.review.abrupt_view                       # val 분할 30명
    python -m ventflow.review.abrupt_view --split test --n 30 --seed 3

- 환자: 분할 안에서 무작위로 n명, 환자마다 코호트 사례가 있는 ICU 입실 하나. 모델 추론은 하지 않는다.
- 급변 점수(매시간): 입실 중 매 시각 t를 t₀로 보고 [t − 6h, t]와 (t, t + 6h]의 평균 변화·변동 변화를
  features/abrupt.py와 같은 기준(학습 분할 유지 사례의 중앙값·MAD, 문턱 = 유지 사례 A의 95백분위)으로
  표준화해 A = √(평균 z²)를 낸다. 회고적 표시라 t 뒤 6시간 측정을 쓰고 저장 시각은 따지지 않는다.
  앞뒤 구간이 입실 안에 다 들어가는 시각만 낸다.
- 화면: 왼쪽 환자 목록, 오른쪽 선택한 환자의 시간축(입실 후 시간)을 두 겹으로: 위는 입실 전체를 한 폭에(개요),
  아래는 보이는 폭 48시간에 가로 스크롤(상세). 개요의 사각형이 상세가 보는 구간이고, 개요를 누르면 그리로 이동
  ① 급변 점수 A 히트맵 막대(진할수록 큼)와 문턱을 넘은 시각 표시
  ② 호흡 지원 상태(실내 공기·저유량 산소·HFNC·NIV·침습 환기, data/support.py)
  ③ 급변 변수(HR·MAP·SpO₂·RR·체온) 실제 측정. 발관 사례의 t₀를 세로선으로.
  마우스를 올리면 그 시각의 A, 지원 상태, 바이탈을 보여 준다.
- 예측 범위(--serve): 모델을 올린 로컬 서버(127.0.0.1)를 띄운다. 시간축을 누르면 가장 가까운 예측 가능 시점
  (침습 환기 중 코호트 t₀)에서 그 시점까지의 이력으로 발관·유지 두 조건의 24시간을 생성해(--run 모델, 표본
  --samples개, 두 조건 같은 난수) 바이탈 10–90% 범위와 중앙값을 상세 화면에 겹쳐 보인다(버튼으로 한 조건만).
  생성에는 t₀까지 저장된 값만 쓴다. 생성한 급변 값은 표시하지 않는다. --serve 없이 만든 HTML 파일에는 예측이 없다.

    python -m ventflow.review.abrupt_view --serve              # http://127.0.0.1:8765 를 브라우저로 연다
- 환자 단위 자료가 들어 있으므로 로컬에서만 연다(2.5). 화면에는 subject_id·날짜 대신 번호(P1, …)와 입실 후
  상대 시간만 넣는다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ventflow.config.settings import PROJECT_ROOT
from ventflow.data.cohort import CohortConfig

LABEL = {"hr": ("HR", "/분"), "map": ("MAP", "mmHg"), "spo2": ("SpO₂", "%"), "rr": ("RR", "/분"),
         "temperature": ("체온", "°C"), "sbp": ("SBP", "mmHg"), "dbp": ("DBP", "mmHg")}
STATES = ["실내 공기", "저유량 산소", "HFNC", "NIV", "침습 환기"]


def load_feature_space(run: str):
    from ventflow.features.dataset import FeatureSpace

    ck = torch.load(PROJECT_ROOT / "outputs" / run / "model.pt", map_location="cpu", weights_only=False)
    return FeatureSpace.from_dict(ck["extra"]["feature_space"])


def pick_stays(cases: pd.DataFrame, split: str, n: int, rng: np.random.Generator) -> list[int]:
    """분할 안 환자 n명, 환자마다 사례가 있는 입실 하나(무작위)."""
    c = cases[cases.split == split]
    subj = c.subject_id.unique()
    subj = subj[rng.permutation(len(subj))][:n]
    out = []
    for s in subj:
        st = c.loc[c.subject_id == s, "stay_id"].unique()
        out.append(int(st[rng.integers(len(st))]))
    return out


def _cum(t: np.ndarray, x: np.ndarray):
    return np.r_[0.0, np.cumsum(x)], np.r_[0.0, np.cumsum(x * x)]


def _win(t, s1, s2, lo_idx, hi_idx):
    n = (hi_idx - lo_idx).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (s1[hi_idx] - s1[lo_idx]) / n
        var = (s2[hi_idx] - s2[lo_idx] - n * mu * mu) / (n - 1)
    mu = np.where(n > 0, mu, np.nan)
    sd = np.where(n >= 3, np.sqrt(np.clip(var, 0, None)), np.nan)
    return mu, sd


def hourly_abrupt(obs: dict, grid_h: np.ndarray, ref) -> tuple[np.ndarray, np.ndarray]:
    """{변수: (시각 h, 값)} 정렬 관측, 격자 시각 → A [T], 변수별 z [T, 2V](features/abrupt.py와 같은 정의).
    이전 구간 [t − W, t], 이후 구간 (t, t + W], SD는 측정 3개 이상."""
    from ventflow.features import abrupt as AB

    W, V = float(ref.hours), len(ref.vars)
    F = np.full((len(grid_h), 2 * V), np.nan)
    for j, v in enumerate(ref.vars):
        if v not in obs or not len(obs[v][0]):
            continue
        t, x = obs[v]
        s1, s2 = _cum(t, x)
        a = np.searchsorted(t, grid_h - W, "left")
        b = np.searchsorted(t, grid_h, "right")
        c = np.searchsorted(t, grid_h + W, "right")
        mu0, sd0 = _win(t, s1, s2, a, b)
        mu1, sd1 = _win(t, s1, s2, b, c)
        eps = AB.EPS[v]
        F[:, j] = mu1 - mu0
        with np.errstate(invalid="ignore"):
            F[:, V + j] = np.log((sd1 + eps) / (sd0 + eps))
    return ref.magnitude(F), (F - ref.center) / ref.scale


def support_hourly(stay_id: int, times: pd.DatetimeIndex, vent: pd.DataFrame, text: pd.DataFrame) -> np.ndarray:
    from ventflow.data.support import state_at

    pts = pd.DataFrame({"stay_id": stay_id, "time": times})
    st, _ = state_at(pts, vent, text)
    return st


def stay_record(k: int, stay_id: int, ctx, stays: pd.DataFrame, vent, text, ref, thr: float) -> tuple[dict, dict]:
    """화면 자료와 코호트 시점 색인 {h: 입실 후 시각, pos: 사례 위치, action: 관찰 전략}(시각 순)."""
    from ventflow.features.dataset import hours

    srow = stays.loc[stays.stay_id == stay_id].iloc[0]
    intime, outtime = pd.Timestamp(srow.intime), pd.Timestamp(srow.outtime)
    cs = ctx.cases[ctx.cases.stay_id == stay_id]
    death = cs.death_time.dropna()
    end = min(outtime, death.iloc[0]) if len(death) and death.iloc[0] < outtime else outtime
    h_in, h_end = float(hours(np.array([intime]))[0]), float(hours(np.array([end]))[0])
    los = h_end - h_in
    # 관측(출력 변수 정의, 원래 단위)
    var, t, _, val = ctx.disp.slice(stay_id)
    obs, vit = {}, {}
    for code, v in enumerate(ctx.vars):
        m = (var == code) & (t >= h_in) & (t <= h_end)
        if not m.any():
            continue
        o = np.argsort(t[m], kind="stable")
        tt, xx = t[m][o] - h_in, val[m][o].astype(float)
        obs[v] = (tt, xx)
        if v in ref.vars:
            vit[v] = {"label": LABEL.get(v, (v, ""))[0], "unit": LABEL.get(v, (v, ""))[1],
                      "t": [round(float(a), 3) for a in tt], "x": [round(float(a), 2) for a in xx]}
    # 매시간 급변 점수(앞뒤 구간이 입실 안에 들어가는 시각만)
    grid = np.arange(0.0, np.floor(los) + 1.0)
    A, _ = hourly_abrupt(obs, grid, ref)
    ok = (grid >= ref.hours) & (grid <= los - ref.hours)
    A = np.where(ok, A, np.nan)
    st = support_hourly(stay_id, intime + pd.to_timedelta(grid, unit="h"), vent, text)
    ext = cs.loc[cs.action == 0, "t0"]
    ch = ((cs.t0 - intime) / pd.Timedelta(hours=1)).to_numpy(float)
    o = np.argsort(ch)
    index = {"h": ch[o], "pos": np.flatnonzero((ctx.cases.stay_id == stay_id).to_numpy())[o],
             "action": cs.action.to_numpy()[o].astype(int),
             "early": (cs["viewer_early"].to_numpy(bool) if "viewer_early" in cs else np.zeros(len(cs), bool))[o]}
    r = lambda a, d=2: [None if not np.isfinite(x) else round(float(x), d) for x in a]  # noqa: E731
    return {"id": f"P{k + 1}", "los_h": round(los, 1), "died": bool(len(death) and death.iloc[0] <= outtime),
            "ext_t0": [round(float((pd.Timestamp(x) - intime) / pd.Timedelta(hours=1)), 2) for x in ext],
            "n_cases": int(len(cs)), "grid": grid.astype(int).tolist(), "A": r(A),
            "support": [int(x) for x in st], "vitals": vit,
            "max_A": None if not np.isfinite(A).any() else round(float(np.nanmax(A)), 2),
            "hours_over": int(np.nansum(A > thr))}, index


CHANNEL_LABEL = {"fio2": "FiO₂", "peep": "PEEP", "ps": "PS", "rr_set": "설정 RR", "vt_set": "설정 VT",
                 "fluid": "수액", "vaso": "승압제", "sed": "진정제", "nmb": "근이완제"}


def _names(idx) -> list[str]:
    from ventflow.data.therapy import CHANNEL_NAMES

    return [CHANNEL_NAMES[i] for i in idx]


class Forecasting:
    """서버에서 누른 시각(화면이 1시간 안의 예측 시점으로 맞춰 보냄)에 가장 가까운 예측 가능 시점(코호트 t₀)의 24시간을 발관·유지 두 조건으로 생성해 바이탈
    10·50·90% 분위수를 낸다(사망 뒤 값 제외). 누를 때마다 새 난수로 다시 생성한다(한 번의 생성 안에서 두 조건은
    같은 난수). 생성한 급변 값은 내지 않는다."""

    def __init__(self, f, ctx, asm, vars_, index: list[dict], n: int, seed: int, variants=None):
        from .forecaster import QueryGrid

        self.f, self.ctx, self.asm, self.index, self.n, self.seed = f, ctx, asm, index, n, seed
        h = QueryGrid.hourly(ctx.vars)  # 첫 1시간도 촘촘히: 0.25, 0.5, 1, 2, …, 24
        self.grid = QueryGrid(np.concatenate([np.array([0.25, 0.5], np.float32), h.times]), h.variables)
        self.vi = {v: j for j, v in enumerate(self.grid.variables)}
        self.vars = [v for v in vars_ if v in self.vi]
        self.calls = 0
        self.variants = variants or {}

    def __call__(self, pi: int, h: float, fix: str | None = None, variant: str | None = None) -> dict:
        """수액·약물은 두 시나리오, 호흡 처치는 관찰된 유지 시나리오에서 고정한다."""
        import warnings

        from .export import postprocess_grid
        from .forecaster import EXTUBATION, MAINTAIN

        ix = self.index[pi]
        if not len(ix["h"]):
            return {"error": "이 입실에는 예측 가능 시점(침습 환기 중 코호트 t₀)이 없습니다."}
        k = int(np.argmin(np.abs(ix["h"] - h)))
        t = time.time()
        self.calls += 1
        pos = int(ix["pos"][k])
        f = self.variants[variant] if variant else self.f
        # 모델을 고르는 비교 화면(실험 1·2)에서는 같은 시점에 모델마다 같은 난수를 쓴다.
        seed = self.seed + pos if variant else self.seed + pos + 100003 * self.calls
        # 모델마다 자기 특성 공간으로 사례를 조립한다(GraFITi 등 입력 구성이 다른 모델).
        ex = self.ctx.assembler(f.fs).example(pos, rng=None)  # 특성 공간별로 캐시된다
        q = {}
        obs_a = int(ix["action"][k])
        fixed = ()
        shared = ()
        if fix:
            from ventflow.data.therapy import channel_indices

            if not f.fs.therapy:
                return {"error": "이 모델은 처치 채널 사슬이 없어 실제 처치로 고정할 수 없습니다(train --therapy-chain)."}
            fixed = channel_indices(fix)
            fluid_and_medication = set(channel_indices("fluid,drug"))
            shared = tuple(channel for channel in fixed if channel in fluid_and_medication)
        conds = ((0, EXTUBATION), (1, MAINTAIN))
        fixed_by_scenario = {}
        model = f.model
        for a, cond in conds:
            channels = fixed if a == obs_a == 1 else shared
            fixed_by_scenario[str(a)] = [CHANNEL_LABEL.get(n, n) for n in _names(channels)] if channels else []
            model.fix_actual = channels
            try:
                with torch.no_grad():
                    x = f.sample_examples([ex], self.grid, cond, self.n, seed)[0]  # 두 조건 같은 난수
            finally:
                model.fix_actual = ()
            pp = postprocess_grid(x, self.grid.times, self.grid.variables)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # 모든 표본이 사망 뒤인 시각
                q[str(a)] = {LABEL.get(v, (v, ""))[0]: [[None if not np.isfinite(z) else round(float(z), 1) for z in row]
                                                        for row in np.nanquantile(pp[:, :, self.vi[v]], [0.1, 0.5, 0.9], axis=0)]
                             for v in self.vars}
        out = {"t0": round(float(ix["h"][k]), 2), "observed": obs_a, "early": bool(ix["early"][k]),
               "fixed": fixed_by_scenario, "fix_requested": bool(fix), "n": self.n, "q": q, "run": self.calls,
               "times": [float(t) for t in self.grid.times],
               "variant": variant}
        print(f"예측 범위: P{pi + 1} 입실 후 {ix['h'][k]:.1f}h, 발관·유지 표본 {self.n}개씩, {time.time() - t:.1f}s", flush=True)
        return out


def serve(page: str, fc: Forecasting | None, port: int) -> None:
    """127.0.0.1에서만 받는다. GET / → 화면, GET /forecast?p=&h= → JSON."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse

    from .experiment_results import PAGE_PATH, read_results

    body = page.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, data: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path == "/":
                return self._send(200, body, "text/html; charset=utf-8")
            if u.path == "/experiment-results":
                return self._send(200, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/experiment-results":
                result = json.dumps(read_results(PROJECT_ROOT / "outputs"), allow_nan=False)
                return self._send(200, result.encode("utf-8"), "application/json")
            if u.path == "/forecast" and fc is not None:
                q = parse_qs(u.query)
                try:
                    res = fc(int(q["p"][0]), float(q["h"][0]), q.get("fix", [None])[0] or None,
                             q.get("variant", [None])[0] or None)
                except (KeyError, ValueError, IndexError) as e:
                    res = {"error": f"잘못된 요청: {e}"}
                except Exception as e:  # noqa: BLE001 — 생성 실패도 화면에 알린다
                    import traceback

                    traceback.print_exc()
                    res = {"error": f"생성 실패: {e}"}
                return self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
            return self._send(404, b"not found", "text/plain")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"서버: http://127.0.0.1:{port}  (종료: Ctrl+C, 환자 단위 자료이므로 이 컴퓨터에서만 연다)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="급변 점수 살펴보기(ICU 입실 전체 시간축, 모델 추론 없음)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=30, help="환자 수(환자당 입실 하나)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run", default="re_v21", help="예측 범위를 만들 생성 모델(--serve 없으면 출력 변수 부호만 빌림)")
    ap.add_argument("--serve", action="store_true", help="로컬 서버를 띄워 누른 시점의 24시간 예측 범위를 생성")
    ap.add_argument("--results-only", action="store_true", help="모델을 올리지 않고 실험 2 결과 뷰어만 연다")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--samples", type=int, default=100, help="--serve: 조건마다 생성 표본 수")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--out", default=None, help="기본: outputs/review/abrupt_view_<split>.html")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    ap.add_argument("--treat-w", type=float, default=1.0,
                    help="--serve: 처치 guidance 세기(FM, train --treat-drop 모델). 처치 영향을 w배로")
    ap.add_argument("--min-icu-hours", type=float, default=24.0,
                    help="--serve: 예측 시점을 ICU 입실 후 이 시간부터(뷰어 전용, 코호트는 48시간). 48이면 코호트 그대로")
    args = ap.parse_args(argv)
    if args.results_only:
        from .experiment_results import PAGE_PATH

        serve(PAGE_PATH.read_text(encoding="utf-8"), None, args.port)
        return 0

    from tqdm import tqdm

    from ventflow.features.dataset import NS

    from .context import ReviewContext
    from .scenarios import abrupt_setup

    ctx = ReviewContext(Path(args.m1), Path(args.m2), args.seed)
    stay_ids = pick_stays(ctx.cases, args.split, args.n, np.random.default_rng(args.seed))
    min_icu = CohortConfig().min_icu_hours
    if args.serve and args.min_icu_hours < min_icu:
        n_early = ctx.extend_early(stay_ids, args.min_icu_hours)
        min_icu = args.min_icu_hours
        print(f"뷰어 전용 이른 예측 시점: 입실 후 {min_icu:g}–{CohortConfig().min_icu_hours:g}시간 사례 {n_early}개 추가")
    f = None
    variants = {}
    if args.serve:
        from ventflow.config import seed_everything, select_device

        from .forecaster import load_forecaster

        seed_everything(args.seed)
        device = select_device(args.device)
        outputs = PROJECT_ROOT / "outputs"
        f = load_forecaster(outputs / args.run, device)
        f.model.treat_w = args.treat_w
        loaded = {args.run: f}

        def load(run):
            """같은 체크포인트를 두 번 올리지 않는다(re_v21은 실험 1·2에 모두 쓰인다)."""
            if run not in loaded:
                loaded[run] = load_forecaster(outputs / run, device)
            return loaded[run]

        main_fs = f.fs.to_dict()
        if args.run in EXP2_RUNS and args.treat_w == 1.0:
            from ventflow.guidance.physiology import flow_signature, load_physiology_classifier

            from .forecaster import PhysiologyForecaster

            artifact = outputs / "exp2_physiology" / "physiology.pt"
            classifier, checkpoint = load_physiology_classifier(artifact, device) if artifact.is_file() else (None, None)
            for run in (args.run, *(run for run in EXP2_RUNS if run != args.run)):
                if not (outputs / run / "model.pt").is_file():
                    continue
                base = load(run)
                if not (base.model.is_fm and base.model.cfg.discrete_states and base.fs.to_dict() == main_fs):
                    continue
                variants[f"{run}:off"] = PhysiologyForecaster(base)
                if checkpoint is not None and checkpoint["signature"] == flow_signature(base.model, base.fs):
                    variants[f"{run}:on"] = PhysiologyForecaster(base, classifier)
        if args.run in EXP1_RUNS and args.treat_w == 1.0:
            # 실험 1: 평가(ventflow.evaluate)와 같은 direct conditioning + 첫 상태 정합성 필터로 생성한다.
            # 특성 공간이 달라도 된다. 사례는 모델마다 자기 특성 공간으로 다시 조립한다(Forecasting.__call__).
            for run in (args.run, *(run for run in EXP1_RUNS if run != args.run)):
                if (outputs / run / "model.pt").is_file():
                    variants[f"{run}:exp1"] = load(run)
        f = variants.get(f"{args.run}:off", variants.get(f"{args.run}:exp1", f))
    asm = ctx.assembler(f.fs if f is not None else load_feature_space(args.run))
    ref, thr = abrupt_setup(ctx, asm, args.seed)
    # 호흡 지원 상태: 발관에서 자르지 않은 원래 환기 구간과 기기 기록
    m1, m2 = Path(args.m1), Path(args.m2)
    vent = pd.read_parquet(m1 / "raw" / "ventilation.parquet")
    vent = vent[vent.stay_id.isin(stay_ids)].copy()
    vent["starttime"], vent["endtime"] = vent.starttime.astype(NS), vent.endtime.astype(NS)
    text = pd.read_parquet(m2 / "obs_text.parquet", filters=[("stay_id", "in", stay_ids)])
    text["charttime"] = text.charttime.astype(NS)
    stays = ctx.stays.copy()
    stays["intime"], stays["outtime"] = stays.intime.astype(NS), stays.outtime.astype(NS)
    built = [stay_record(k, s, ctx, stays, vent, text, ref, thr)
             for k, s in enumerate(tqdm(stay_ids, desc="입실", unit="명"))]
    recs, index = [b[0] for b in built], [b[1] for b in built]
    for rec, ix in zip(recs, index):
        rec["cohort_h"] = [round(float(h), 2) for h in ix["h"]]
        rec["early_h"] = [round(float(h), 2) for h, e in zip(ix["h"], ix["early"]) if e]
    meta = {"split": args.split, "n": len(recs), "seed": args.seed, "thr": round(thr, 3), "hours": int(ref.hours),
            "vars": [LABEL.get(v, (v, ""))[0] for v in ref.vars], "states": STATES,
            "forecast": None if f is None else {"run": args.run, "samples": args.samples, "therapy": bool(f.fs.therapy),
                    "variants": [{"key": k, **variant_label(k)} for k in variants]},
            "cohort": {"min_icu_h": min_icu, "base_icu_h": CohortConfig().min_icu_hours,
                       "min_vent_h": CohortConfig().min_vent_hours}}
    out = Path(args.out) if args.out else PROJECT_ROOT / "outputs" / "review" / f"abrupt_view_{args.split}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"meta": meta, "patients": recs}, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace('"__DATA__"', data)
    if f is not None:
        serve(page, Forecasting(f, ctx, asm, ref.vars, index, args.samples, args.seed, variants), args.port)
        return 0
    out.write_text(page, encoding="utf-8")
    print(f"저장: {out} (환자 단위 자료, 로컬에서만 열 것)")
    return 0


# 실험 2 모델: direct conditioning, 결정 없는 FM, 경로를 보지 않는 결정 없는 FM(결정은 분류기로만 들어간다).
EXP2_RUNS = ("re_v21", "exp2_fm_base", "exp2_fm_pathfree")
# 실험 1 모델: Transformer FM, Transformer NF(re_v21의 상태·처치 사슬 + NF), GraFITi NF.
EXP1_RUNS = ("re_v21", "exp1_nf", "grafiti_nf")
EXP1_LABEL = {"re_v21": "Transformer FM", "exp1_nf": "Transformer NF", "grafiti_nf": "GraFITi NF"}


def variant_label(key: str) -> dict:
    """Forecast 선택 상자의 묶음(group)과 항목 이름(label)."""
    run, mode = key.split(":")
    if mode == "exp1":
        return {"group": "Experiment 1", "label": f"{EXP1_LABEL.get(run, run)} ({run})"}
    return {"group": "Experiment 2", "label": f"{run} · Guidance {'On' if mode == 'on' else 'Off'}"}

PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>급변 점수 살펴보기</title>
<style>
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--empty:#f0f0f0;--series-1:#257de0;--ext:#f47230;--mnt:#00b894;--flag:#dc3c3d;--sel:#e9f2fd}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--empty:#242424;--series-1:#338ced;--ext:#e76624;--mnt:#00a888;--sel:#1d2a3a}}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font:13px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh}
.wrap{display:grid;grid-template-columns:250px 1fr;gap:14px;padding:16px;max-width:1500px;margin:0 auto}
h1{font-size:18px;margin:0 0 2px} p{color:var(--text-secondary);margin:2px 0}
.list{background:var(--surface-1);border-radius:8px;padding:6px;max-height:calc(100vh - 40px);overflow:auto;position:sticky;top:16px}
.item{display:grid;grid-template-columns:40px 1fr;gap:2px 8px;padding:6px 8px;border-radius:6px;cursor:pointer}
.item:hover{background:var(--empty)} .item.on{background:var(--sel)}
.item b{font-size:13px} .item .m{font-size:11px;color:var(--text-secondary);grid-column:2}
.item .spark{grid-column:1 / span 2}
.panel{background:var(--surface-1);border-radius:8px;padding:12px 14px;min-width:0}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--text-secondary);margin:8px 0}
.legend span{display:inline-flex;align-items:center;gap:5px}
.sw{display:inline-block;width:12px;height:10px;border-radius:2px}
svg text{fill:var(--text-secondary);font-size:10px}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--grid);
border-radius:6px;padding:6px 9px;font-size:12px;display:none;z-index:10;box-shadow:0 2px 10px rgba(0,0,0,.18);white-space:nowrap}
#tip .k{color:var(--text-secondary)}
#tip table{border-collapse:collapse;margin-top:6px;font-variant-numeric:tabular-nums}
#tip th,#tip td{padding:3px 6px;text-align:right;border-bottom:1px solid var(--grid)}
#tip th:first-child{text-align:left}
#tip tbody tr:last-child>*{border-bottom:none}
#tip .ext{color:var(--ext)} #tip .mnt{color:var(--mnt)}
#tip .range{color:var(--text-secondary);font-size:11px}
#tip .unit{font-weight:400;color:var(--text-secondary)}
.fcbox{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;margin:10px 0 0;padding:8px 10px;border-radius:6px;background:var(--empty);font-size:12px}
.fcbox button{font:inherit;padding:2px 10px;border-radius:5px;border:1px solid var(--axis);background:var(--surface-1);color:var(--text-primary);cursor:pointer}
.fcbox button.on{box-shadow:inset 0 0 0 1px var(--text-primary);border-color:var(--text-primary)}
.fcbox .msg{color:var(--text-secondary)}
.tl{display:flex;align-items:flex-start}
.tl .lab{flex:none}
.tl .sc{flex:1;overflow-x:auto;overflow-y:hidden;min-width:0}
.tl .sc svg{display:block}
</style></head><body><div class="viz-root"><div class="wrap">
<div><h1>급변 점수</h1><p id="sub"></p><p id="experiment-link" hidden><a href="/experiment-results" style="color:var(--text-primary)">Experiment Results</a></p><div class="list" id="list"></div></div>
<div class="panel" id="panel"></div></div><div id="tip"></div></div>
<script>
const DATA = "__DATA__";
if (location.protocol !== "file:") document.getElementById("experiment-link").hidden = false;
const M = DATA.meta, NS = "http://www.w3.org/2000/svg", tip = document.getElementById("tip");
// 순차 램프(파랑, 연→진): 급변 점수 A, 변수별 |z|. 호흡 지원 상태는 순서형(회색 → 주황 계열 4단계)
// 어두운 화면에서는 작은 값이 배경 쪽(어두운 색)으로 물러나도록 램프를 뒤집는다
const DARK = matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light";
const BLUE = DARK ? ["#0e3d7e","#1757ac","#2370cd","#338ced","#6aabf1","#9dc8f7","#cce3fd"]
                  : ["#cce3fd","#9dc8f7","#6aabf1","#338ced","#2370cd","#1757ac","#0e3d7e"];
const SUP = ["var(--empty)","#fbd3bc","#f6a171","#e76624","#a8400f"];
function el(tag,a,p){const e=document.createElementNS(NS,tag);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function fmt(x,d=1){return x==null?"–":(+x).toFixed(d)}
function ramp(v,max){if(v==null)return "var(--empty)";const i=Math.min(BLUE.length-1,Math.floor(BLUE.length*Math.max(0,v)/max));return BLUE[i]}
function hhmm(h){const d=Math.floor(h/24),r=h-24*d;return (d?`${d}일 `:"")+`${r.toFixed(r%1?1:0)}시간`}

const AMAX = M.thr*2;   // 색 척도: 0 ~ 문턱의 2배(넘으면 가장 진한 색)

function list(){
  document.getElementById("sub").textContent=`${M.split} 분할 무작위 ${M.n}명(seed ${M.seed}). 문턱 A > ${fmt(M.thr,2)}`;
  const L=document.getElementById("list");
  DATA.patients.forEach((p,i)=>{
    const d=document.createElement("div");d.className="item";d.id="it"+i;
    d.innerHTML=`<b>${p.id}</b><span class="m">입실 ${hhmm(p.los_h)} · 최대 A ${fmt(p.max_A,2)}<br>급변 ${p.hours_over}시간${p.ext_t0.length?` · 발관 ${p.ext_t0.length}회`:""}${p.died?" · 사망":""}</span>`;
    const s=el("svg",{viewBox:"0 0 200 8",width:"100%",height:8,preserveAspectRatio:"none",class:"spark"},d);
    const n=p.A.length;p.A.forEach((a,k)=>el("rect",{x:200*k/n,y:0,width:200/n+0.3,height:8,fill:ramp(a,AMAX)},s));
    d.addEventListener("click",()=>show(i));L.appendChild(d)});
}

let selectedVariant = M.forecast?.variants?.[0]?.key || "";
function show(i){
  document.querySelectorAll(".item").forEach(e=>e.classList.remove("on"));document.getElementById("it"+i).classList.add("on");
  const p=DATA.patients[i], P=document.getElementById("panel");P.innerHTML="";
  P.insertAdjacentHTML("beforeend",`<h1>${p.id}</h1><p>ICU 입실 ${hhmm(p.los_h)}${p.died?" (사망)":""}, 코호트 사례 ${p.n_cases}개.
   가로축 = 입실 후 시간. 매시간 t를 기준으로 t 전 ${M.hours}시간과 후 ${M.hours}시간을 비교한 급변 점수.</p>
   <div class="legend"><span>급변 점수 A <span class="sw" style="background:${BLUE[0]}"></span>…<span class="sw" style="background:${BLUE[6]}"></span> 0 → ${fmt(AMAX,1)}+</span>
   <span><span class="sw" style="background:var(--flag)"></span>문턱 초과(급변)</span>
   ${M.states.map((s,k)=>`<span><span class="sw" style="background:${SUP[k]};outline:1px solid var(--grid)"></span>${s}</span>`).join("")}
   <span><svg width="14" height="10"><line x1="7" x2="7" y1="0" y2="10" stroke="var(--text-primary)" stroke-dasharray="2 2"/></svg>발관(코호트 t₀)</span></div>`);
  const ov=draw(P,p,true), dt=draw(P,p,false);
  FC=null;
  if(M.forecast){
    const box=document.createElement("div");box.className="fcbox";P.insertBefore(box,dt.title);
    if(!p.cohort_h.length){box.innerHTML=`<b>24시간 예측 범위</b><span class="msg">이 입실에는 예측 가능 시점(침습 환기 중 코호트 t₀)이 없다</span>`}
    else{
      box.innerHTML=`<b>24시간 예측 범위</b><button data-c="both">Both</button><button data-c="0">Extubation</button><button data-c="1">Maintain</button>
        ${M.forecast.variants.length?`<label>Forecast <select class="variant"></select></label>`:""}
        <span><svg width="26" height="10"><rect width="26" height="10" rx="2" fill="var(--ext)" opacity=".3"/><line x1="0" x2="26" y1="5" y2="5" stroke="var(--ext)" stroke-width="2"/></svg> 발관</span>
        <span><svg width="26" height="10"><rect width="26" height="10" rx="2" fill="var(--mnt)" opacity=".3"/><line x1="0" x2="26" y1="5" y2="5" stroke="var(--mnt)" stroke-width="2" stroke-dasharray="5 3"/></svg> 유지</span>
        ${M.forecast.therapy?`<label style="font-size:12px">Treatment <select class="fix"><option value="">Model-generated</option><option value="all">Fix all to observed</option><option value="oxygen">Fix FiO₂ and PEEP</option><option value="ventilator">Fix ventilator settings</option><option value="fluid">Fix fluids</option><option value="drug">Fix medications</option></select></label>`:""}
        <span class="msg">예측 시점(회색 띠)을 누르면 그 시점에서 24시간을 생성해 10–90% 범위와 중앙값을 보인다</span>`;
      FC={p,i,dt,ov,box,res:null,c:"both",fix:"",variant:selectedVariant,t0:null};
      const variant=box.querySelector("select.variant");
      if(variant){
        const groups={};  // 실험 1·2를 optgroup으로 나눈다
        for(const v of M.forecast.variants){
          if(!groups[v.group]){groups[v.group]=document.createElement("optgroup");groups[v.group].label=v.group;variant.append(groups[v.group])}
          groups[v.group].append(new Option(v.label,v.key));
        }
        variant.value=selectedVariant;
        variant.addEventListener("change",()=>{
          selectedVariant=FC.variant=variant.value;
          if(FC.t0!==null)pick(FC.t0);
        });
      }
      const fx=box.querySelector("select.fix");
      if(fx)fx.addEventListener("change",()=>{FC.fix=fx.value;if(FC.t0!==null)pick(FC.t0)});  // 바꾸면 같은 시점을 다시 생성
      box.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{FC.c=b.dataset.c;markBtn();if(FC.res)drawFc()}));
      markBtn();
      dt.hit.style.cursor="crosshair";
      dt.hit.addEventListener("click",ev=>{const r=dt.svg.getBoundingClientRect();pick((ev.clientX-r.left-dt.PAD/2)/dt.pxh)});
      ov.hit.addEventListener("click",ev=>{const r=ov.svg.getBoundingClientRect();pick((ev.clientX-r.left-ov.PAD/2)/ov.pxh)});
    }
  }
  // 개요에 상세 화면이 보는 48시간 구간을 표시하고, 개요를 누르면 상세를 그 시각으로 옮긴다
  const win=el("rect",{y:1,height:ov.y-14,fill:"none",stroke:"var(--text-primary)","stroke-width":1.5,rx:2},ov.svg);
  function sync(){const h0=Math.max(0,(dt.sc.scrollLeft-dt.PAD/2)/dt.pxh);
    win.setAttribute("x",ov.x(h0));win.setAttribute("width",Math.min(ov.x(p.los_h),ov.x(h0+48))-ov.x(h0))}
  dt.sc.addEventListener("scroll",sync);sync();
  ov.hit.style.cursor="pointer";
  ov.hit.addEventListener("click",ev=>{const r=ov.svg.getBoundingClientRect(), h=(ev.clientX-r.left-ov.PAD/2)/ov.pxh;
    dt.sc.scrollLeft=Math.max(0,dt.x(h-24))});
}

function vitalTooltip(vitals, hour, response, visibleConditions) {
  const elapsed = response ? hour - response.t0 : 0;
  const index = elapsed > 0 ? response.times.findIndex(t => t >= elapsed - 1e-6) : -1;
  const columns = index >= 0 ? visibleConditions : [];
  const labels = { "0": ["발관", "ext"], "1": ["유지", "mnt"] };
  const rows = vitals.map(vital => {
    let observed = null, closest = 1.5;
    vital.t.forEach((t, i) => {
      const distance = Math.abs(t - hour);
      if (distance < closest) { closest = distance; observed = vital.x[i]; }
    });
    const forecasts = columns.map(c => response.q[c]?.[vital.label]?.map(row => row[index]));
    if (observed == null && forecasts.every(f => f?.[1] == null)) return "";
    const predictions = forecasts.map(f => {
      if (f?.[1] == null) return "<td>–</td>";
      const range = f[0] == null || f[2] == null ? "" :
        ` <span class="range">(${fmt(f[0])}–${fmt(f[2])})</span>`;
      return `<td><b>${fmt(f[1])}</b>${range}</td>`;
    }).join("");
    return `<tr><th scope="row">${vital.label} <span class="unit">${vital.unit}</span></th><td>${fmt(observed)}</td>${predictions}</tr>`;
  }).join("");
  if (!rows) return "";
  const headers = columns.map(c => `<th scope="col" class="${labels[c][1]}">${labels[c][0]}<br><span class="range">중앙값 (10–90%)</span></th>`).join("");
  return `<table aria-label="Vital sign comparison"><thead><tr><th scope="col">바이탈</th><th scope="col">관측값</th>${headers}</tr></thead><tbody>${rows}</tbody></table>`;
}

function positionTooltip(event) {
  tip.style.display = "block";
  const margin = 8, gap = 14;
  const { width, height } = tip.getBoundingClientRect();
  const left = event.clientX + gap + width <= innerWidth - margin ?
    event.clientX + gap : event.clientX - width - gap;
  const top = event.clientY + gap + height <= innerHeight - margin ?
    event.clientY + gap : event.clientY - height - gap;
  tip.style.left = Math.max(margin, left) + "px";
  tip.style.top = Math.max(margin, top) + "px";
}

function draw(P,p,fit){
  // fit: 입실 전체를 한 폭에(개요). 아니면 보이는 폭 = 48시간, 긴 입실은 가로 스크롤(상세). 행 이름은 왼쪽 고정
  const LW=78, VIEW_H=48, n=p.grid.length, T1=Math.max(1,p.los_h);
  const title=document.createElement("div");P.appendChild(title);
  title.insertAdjacentHTML("beforeend",`<h3 style="font-size:13px;margin:14px 0 4px">${fit?"입실 전체":"48시간 상세"}</h3>`
    +`<p style="font-size:12px">${fit?"사각형 = 아래 상세 화면이 보는 구간. 누르면 그 시각으로 이동":(T1>VIEW_H?`보이는 폭 = 2일. 가로로 스크롤해 입실 전체(${hhmm(p.los_h)})를 본다`:"보이는 폭 = 2일")}</p>`);
  const tl=document.createElement("div");tl.className="tl";P.appendChild(tl);
  const lab=el("svg",{width:LW,height:10,class:"lab"},tl);
  const sc=document.createElement("div");sc.className="sc";tl.appendChild(sc);
  if(!fit)sc.addEventListener("wheel",ev=>{  // 상세 화면: 세로 휠도 좌우 이동(끝에 닿으면 페이지 스크롤로 넘김)
    const d=Math.abs(ev.deltaX)>Math.abs(ev.deltaY)?ev.deltaX:ev.deltaY, max=sc.scrollWidth-sc.clientWidth;
    if(!d||(d<0&&sc.scrollLeft<=0)||(d>0&&sc.scrollLeft>=max-1))return;
    ev.preventDefault();sc.scrollLeft+=d*(ev.deltaMode===1?20:1)},{passive:false});
  const visW=Math.max(600,P.clientWidth-28-LW), PAD=8, pxh=fit?(visW-PAD)/T1:visW/VIEW_H;
  const W=fit?visW:Math.max(visW,Math.ceil(T1*pxh)+PAD);
  const svg=el("svg",{width:W,height:10,role:"img","aria-label":`${p.id} 입실 시간축(${fit?"전체":"2일 단위"})`},sc);
  const x=h=>PAD/2+h*pxh, cw=pxh;
  let y=4;
  function rowLabel(t,yy,h,strong){el("text",{x:LW-6,y:yy+h/2+3.5,"text-anchor":"end",style:strong?"fill:var(--text-primary);font-weight:600":""},lab).textContent=t}
  // ① A 히트맵
  const hA=fit?18:26; rowLabel("급변 점수 A",y,hA,true);
  p.A.forEach((a,k)=>el("rect",{x:x(p.grid[k])-cw/2,y,width:cw+0.4,height:hA,fill:ramp(a,AMAX)},svg));
  y+=hA+(fit?5:2); const hF=5;
  p.A.forEach((a,k)=>{if(a!=null&&a>M.thr)el("rect",{x:x(p.grid[k])-cw/2,y,width:cw+0.4,height:hF,fill:"var(--flag)"},svg)});
  rowLabel("급변",y-1,hF+2); y+=hF+8;
  // 호흡 지원 상태
  const hs=fit?10:14; rowLabel("호흡 지원",y,hs,true);
  p.support.forEach((s,k)=>el("rect",{x:x(p.grid[k]),y,width:cw+0.4,height:hs,fill:SUP[s]},svg));
  y+=hs+(M.forecast&&p.cohort_h.length?(fit?5:7):12);
  if(M.forecast&&p.cohort_h.length){rowLabel("예측 시점",y-3,9);const E=new Set(p.early_h||[]);  // 이른 시점(코호트 밖, 뷰어 전용)은 흐리게
    p.cohort_h.forEach(h=>el("rect",{x:x(h)-cw/2,y,width:Math.max(cw,1.5),height:3,fill:"var(--text-secondary)",opacity:E.has(h)?0.4:1},svg));y+=3+(fit?6:9)}
  const rows={};
  // ④ 바이탈(세로 척도는 입실 전체의 최소·최대)
  const hv=fit?34:62, vit=Object.values(p.vitals);
  vit.forEach(v=>{
    const xs=v.x; if(!xs.length)return; let lo=Math.min(...xs),hi=Math.max(...xs); if(hi-lo<1e-6){lo-=1;hi+=1}
    const yy=y, yv=a=>yy+hv*(1-(Math.max(lo,Math.min(hi,a))-lo)/(hi-lo));
    rows[v.label]={yv,v};
    el("line",{x1:0,x2:W,y1:yy+hv,y2:yy+hv,stroke:"var(--axis)"},svg);
    if(!fit){el("text",{x:LW-6,y:yy+10,"text-anchor":"end"},lab).textContent=(+hi).toPrecision(3);
      el("text",{x:LW-6,y:yy+hv,"text-anchor":"end"},lab).textContent=(+lo).toPrecision(3)}
    rowLabel(v.label,yy+hv/2-7,14,true);
    let d="";v.t.forEach((t,k)=>{d+=(k&&t-v.t[k-1]<=4?"L":"M")+x(t).toFixed(1)+" "+yv(xs[k]).toFixed(1)+" "});
    el("path",{d,fill:"none",stroke:"var(--series-1)","stroke-width":1.2,"stroke-linejoin":"round"},svg);
    y+=hv+(fit?6:10)});
  // 시간축: 6시간 눈금, 날짜 경계는 진하게
  const tick=fit?(T1>480?48:24):6;
  for(let h=0;h<=T1;h+=tick){const day=h%24===0;
    el("line",{x1:x(h),x2:x(h),y1:4,y2:y-6,stroke:day?"var(--axis)":"var(--grid)","stroke-width":day?0.9:0.6},svg);
    el("text",{x:x(h),y:y+6,"text-anchor":h===0?"start":"middle",style:day?"fill:var(--text-primary)":""},svg).textContent=day?`${h/24}일`:`${h%24}h`}
  p.ext_t0.forEach(t=>el("line",{x1:x(t),x2:x(t),y1:2,y2:y-4,stroke:"var(--text-primary)","stroke-dasharray":"3 3","stroke-width":1.2},svg));
  y+=12; svg.setAttribute("height",y); lab.setAttribute("height",y);
  // 십자선 + 툴팁
  const cross=el("line",{y1:2,y2:y-14,stroke:"var(--text-primary)","stroke-width":0.8,opacity:0},svg);
  const hit=el("rect",{x:0,y:0,width:W,height:y,fill:"transparent"},svg);
  hit.addEventListener("mousemove",ev=>{
    const r=svg.getBoundingClientRect(), h=Math.max(0,Math.min(T1,(ev.clientX-r.left-PAD/2)/pxh));
    const k=Math.max(0,Math.min(n-1,Math.round(h)));cross.setAttribute("x1",x(h));cross.setAttribute("x2",x(h));cross.setAttribute("opacity",1);
    const why=M.forecast&&FC&&FC.p===p?noForecast(p,h,k):null;  // 예측 불가 시점: 빨간 선, 금지 커서, 툴팁에 사유
    cross.setAttribute("stroke",why?"var(--flag)":"var(--text-primary)");cross.setAttribute("stroke-width",why?2:0.8);
    hit.style.cursor=why?"not-allowed":(M.forecast&&FC&&FC.p===p?"crosshair":(fit?"pointer":""));
    const a=p.A[k];
    const forecast=FC&&FC.p===p?FC.res:null;
    tip.innerHTML=(why?`<b style="color:var(--flag)">예측 불가</b> · ${why}<br>`:"")+`<b>입실 후 ${hhmm(h)}</b><br><span class="k">급변 점수 A</span> ${fmt(a,2)}${a!=null&&a>M.thr?" · <b>급변</b>":""}`
      +`<br><span class="k">호흡 지원</span> ${M.states[p.support[k]]}`
      +vitalTooltip(vit,h,forecast,forecast?conds():[]);
    positionTooltip(ev);
  });
  hit.addEventListener("mouseleave",()=>{tip.style.display="none";cross.setAttribute("opacity",0)});
  return {svg,sc,hit,x,pxh,PAD,y,rows,title,fit};
}

// ----------------------------------------------------------------------------- 24시간 예측 범위(미리 생성)
let FC=null;
function conds(){const c=FC.c==="both"?["0","1"]:[FC.c];return FC.res?c.filter(k=>FC.res.q[k]):c}
function markBtn(){FC.box.querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.c===FC.c))}
function noForecast(p,h,k){
  // 누른 곳 1시간 안에 예측 시점이 없으면 사유 문자열, 있으면 null
  const H=p.cohort_h;if(H.some(t=>Math.abs(t-h)<=1))return null;
  if(!H.length)return "이 입실에는 예측 시점이 없음";
  if(p.support[k]!==4)return "침습 환기 중이 아님";
  if(h<M.cohort.min_icu_h)return `입실 후 ${M.cohort.min_icu_h}시간 전`;
  if(h<H[0])return `연속 침습 환기 ${M.cohort.min_vent_h}시간 미만`;
  return "환기 종료 직전이거나 코호트 제외 구간(기관절개·계획외 발관 뒤 등)"}
function pick(h){
  // 누른 시각에서 가장 가까운 예측 시점을 서버에 요청
  const H=FC.p.cohort_h;let k=0;H.forEach((t,q)=>{if(Math.abs(t-h)<Math.abs(H[k]-h))k=q});
  const t0=H[k],dt=FC.dt,want=FC,msg=FC.box.querySelector(".msg");
  const why=noForecast(FC.p,h,Math.max(0,Math.min(FC.p.grid.length-1,Math.round(h))));
  if(why){  // 누른 곳 1시간 안에 예측 시점이 없으면 다른 시점으로 옮기지 않고 실패를 알린다
    msg.innerHTML=`<b style="color:var(--flag)">이동 불가</b>: 입실 후 ${hhmm(Math.max(0,h))} — ${why}. 회색 띠 위를 누른다.`;
    return}
  FC.t0=t0;
  FC.res=null;
  [FC.ov,FC.dt].forEach(plot=>plot.svg.querySelector("g.fc")?.remove());
  const req=(FC.req=(FC.req||0)+1);
  const vl=dt.sc.scrollLeft,vw=dt.sc.clientWidth;
  if(dt.x(t0)<vl||dt.x(t0+24)>vl+vw)dt.sc.scrollLeft=Math.max(0,dt.x(t0-12));
  const pend=dt.svg.querySelector("g.pend");if(pend)pend.remove();
  const g0=el("g",{class:"pend"});dt.svg.insertBefore(g0,dt.hit);
  el("line",{x1:dt.x(t0),x2:dt.x(t0),y1:2,y2:dt.y-14,stroke:"var(--text-primary)","stroke-width":2,"stroke-dasharray":"4 3"},g0);
  el("text",{x:dt.x(t0)+5,y:14,style:"fill:var(--text-primary);font-weight:600;font-size:12px"},g0).textContent="생성 중…";
  msg.innerHTML=`<b>입실 후 ${hhmm(t0)}</b>에서 발관·유지 24시간 생성 중…`;
  fetch(`/forecast?p=${FC.i}&h=${t0}`+(FC.fix?`&fix=${encodeURIComponent(FC.fix)}`:"")+(FC.variant?`&variant=${encodeURIComponent(FC.variant)}`:"")).then(r=>r.json()).then(res=>{
    if(want!==FC||req!==FC.req)return;g0.remove();
    if(res.error){msg.textContent=res.error;return}
    FC.res=res;drawFc();
  }).catch(e=>{if(want!==FC||req!==FC.req)return;g0.remove();msg.textContent="서버에 연결하지 못했다(--serve로 띄운 http://127.0.0.1 주소에서 열었는지 확인): "+e});
}
function drawFc(){[FC.ov,FC.dt].forEach(drawFcOn);msgFc()}  // 입실 전체와 48시간 화면 둘 다
function drawFcOn(dt){
  const res=FC.res,t0=res.t0,sw=dt.fit?1.2:2;
  const old=dt.svg.querySelector("g.fc");if(old)old.remove();
  const g=el("g",{class:"fc"});dt.svg.insertBefore(g,dt.hit);
  el("rect",{x:dt.x(t0),y:2,width:dt.x(t0+24)-dt.x(t0),height:dt.y-16,fill:"var(--text-primary)",opacity:0.04},g);
  el("line",{x1:dt.x(t0),x2:dt.x(t0),y1:2,y2:dt.y-14,stroke:"var(--text-primary)","stroke-width":1.5},g);
  // t₀(0시간)는 직전 관측값 한 점에서 시작해 0.25, 0.5, 1, 2, …, 24시간 범위로 벌어진다
  const tt=[0,...res.times], xs=tt.map(s=>dt.x(t0+s)), J=tt.length;
  const last=v=>{let b=null;v.t.forEach((t,k)=>{if(t<=t0+1e-6)b=v.x[k]});return b};
  conds().forEach(c=>{const col=c==="0"?"var(--ext)":"var(--mnt)";
    for(let [lab,f] of Object.entries(res.q[c])){const r=dt.rows[lab];if(!r||!f)continue;
      const b=last(r.v);f=f.map(row=>[b,...row]);
      let up="",dn="",md="";
      xs.forEach((xx,j)=>{if(f[0][j]==null||f[2][j]==null)return;up+=(up?"L":"M")+xx.toFixed(1)+" "+r.yv(f[2][j]).toFixed(1)+" "});
      for(let j=J-1;j>=0;j--){if(f[0][j]==null||f[2][j]==null)continue;dn+="L"+xs[j].toFixed(1)+" "+r.yv(f[0][j]).toFixed(1)+" "}
      xs.forEach((xx,j)=>{if(f[1][j]==null)return;md+=(md?"L":"M")+xx.toFixed(1)+" "+r.yv(f[1][j]).toFixed(1)+" "});
      if(up)el("path",{d:up+dn+"Z",fill:col,opacity:0.22},g);
      if(md)el("path",{d:md,fill:"none",stroke:col,"stroke-width":sw,"stroke-dasharray":c==="1"?(dt.fit?"3 2":"6 3"):"none","stroke-linejoin":"round"},g)}});
}
function msgFc(){const res=FC.res,t0=res.t0;
  FC.box.querySelector(".msg").innerHTML=`t₀ = 입실 후 <b>${hhmm(t0)}</b> · 생성 ${res.run}회째 · 실제 결정 <b>${res.observed?"유지":"발관"}</b> · 조건마다 표본 ${res.n}개, 10–90% 범위와 중앙값`
    +(res.fix_requested?`<br><b>실제 처치로 고정</b> · 발관: ${res.fixed["0"].join("·")||"모델이 생성"} · 유지: ${res.fixed["1"].join("·")||"모델이 생성"}. 고정은 기록이 있는 시간에 적용됩니다.`:"")
    +(res.early?`<br><b>코호트 밖 시점</b>(입실 후 ${M.cohort.base_icu_h}시간 전, 뷰어 전용): 모델은 ${M.cohort.base_icu_h}시간 이후 사례로만 학습해 이력이 짧은 이 시점은 학습 분포 밖이다`:"");
}
list(); show(0);
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
