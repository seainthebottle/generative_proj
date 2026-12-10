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
  ② 변수별 기여(|z|가 큰 쪽) 히트맵
  ③ 호흡 지원 상태(실내 공기·저유량 산소·HFNC·NIV·침습 환기, data/support.py)
  ④ 급변 변수(HR·MAP·SpO₂·RR·체온) 실제 측정. 발관 사례의 t₀를 세로선으로.
  마우스를 올리면 그 시각의 A, 지원 상태, 바이탈을 보여 준다.
- --serve: 모델을 올린 로컬 서버(127.0.0.1)를 띄운다. 상세 화면에서 코호트 시점(침습 환기 중 t₀ 후보)을 누르면
  그 시점부터 24시간을 발관 또는 유지 조건으로 생성해 겹쳐 보인다(바이탈 10–90% 범위·중앙값, 호흡 지원 상태
  확률, 생성 급변 확률, 24시간 사망 확률, 예시 표본 경로와 그중 급변한 표본). 코호트 시점이 아닌 시각(발관 뒤 등)은
  모델 범위 밖이라 생성하지 않는다. 환자를 고르면 예측 가능 시점마다(--risk-every 간격) 관찰 전략으로 24시간을
  생성하고, 표본마다 급변 점수(t 전 6시간 실제 이력 대 t 후 6시간 생성 경과)가 문턱을 넘는 비율을 "급변 가능성" 띠로
  실제 급변 점수 아래에 그린다. 즉 t 직후 6시간 안 급변 확률이며 같은 시각의 실제 A(t)와 비교한다(처음 고를 때
  계산, 이후 재사용).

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
    """화면 자료와 (서버용) 코호트 시점 색인 {h: 입실 후 시각, pos: 사례 위치, action: 관찰 전략}."""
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
    A, Z = hourly_abrupt(obs, grid, ref)
    ok = (grid >= ref.hours) & (grid <= los - ref.hours)
    A = np.where(ok, A, np.nan)
    Z = np.where(ok[:, None], Z, np.nan)
    V = len(ref.vars)
    with np.errstate(invalid="ignore"):
        zvar = np.fmax(np.abs(Z[:, :V]), np.abs(Z[:, V:]))  # 변수별 기여: 평균 변화·변동 변화 중 큰 |z|
    st = support_hourly(stay_id, intime + pd.to_timedelta(grid, unit="h"), vent, text)
    ext = cs.loc[cs.action == 0, "t0"]
    ch = ((cs.t0 - intime) / pd.Timedelta(hours=1)).to_numpy(float)
    o = np.argsort(ch)
    index = {"h": ch[o], "pos": np.flatnonzero((ctx.cases.stay_id == stay_id).to_numpy())[o],
             "action": cs.action.to_numpy()[o].astype(int)}
    r = lambda a, d=2: [None if not np.isfinite(x) else round(float(x), d) for x in a]  # noqa: E731
    return {"id": f"P{k + 1}", "los_h": round(los, 1), "died": bool(len(death) and death.iloc[0] <= outtime),
            "ext_t0": [round(float((pd.Timestamp(x) - intime) / pd.Timedelta(hours=1)), 2) for x in ext],
            "n_cases": int(len(cs)), "cohort_h": [round(float(a), 2) for a in index["h"]],
            "grid": grid.astype(int).tolist(), "A": r(A),
            "zvar": {LABEL.get(v, (v, ""))[0]: r(zvar[:, j], 1) for j, v in enumerate(ref.vars)},
            "support": [int(x) for x in st], "vitals": vit,
            "max_A": None if not np.isfinite(A).any() else round(float(np.nanmax(A)), 2),
            "hours_over": int(np.nansum(A > thr))}, index


class Forecasting:
    """서버에서 누른 시점의 24시간 생성. 코호트 시점(±1시간 안)에서만, 사례마다 같은 seed."""

    def __init__(self, f, ctx, asm, ref, thr: float, index: list[dict], n: int, seed: int,
                 risk_n: int = 50, risk_every: float = 2.0, n_paths: int = 8):
        from .forecaster import QueryGrid

        self.f, self.ctx, self.asm, self.ref, self.thr = f, ctx, asm, ref, thr
        self.index, self.n, self.seed = index, n, seed
        self.risk_n, self.risk_every, self.n_paths = risk_n, risk_every, n_paths
        self.grid = QueryGrid.hourly(ctx.vars)
        self.vi = {v: j for j, v in enumerate(self.grid.variables)}
        self.cache: dict = {}
        self.risk_cache: dict = {}

    def _over(self, pos: int, pp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """표본 [n, T, V] → 표본별 (급변 여부, 잴 수 있음) [n](A > 문턱). 이전 구간은 실제 이력."""
        from ventflow.features import abrupt as AB

        pre, _ = self.asm.abrupt_parts(pos, self.ref.hours, self.ref.vars)
        g = {v: pp[:, :, self.vi[v]] for v in AB.base_vars(self.ref.vars) if v in self.vi}
        A = self.ref.magnitude(AB.features_grid(pre, g, self.ref.hours, self.ref.vars))
        return np.isfinite(A) & (A > self.thr), np.isfinite(A)

    def risk(self, pi: int) -> dict:
        """입실의 예측 가능 시점마다(risk_every 간격) 관찰 전략 조건으로 생성한 급변 확률."""
        from .export import postprocess_grid
        from .forecaster import EXTUBATION, MAINTAIN

        if pi in self.risk_cache:
            return self.risk_cache[pi]
        ix = self.index[pi]
        keep, last = [], -np.inf
        for k, h in enumerate(ix["h"]):
            if h - last >= self.risk_every - 1e-6:
                keep.append(k)
                last = h
        t = time.time()
        p = np.full(len(keep), np.nan)
        for a, cond in ((0, EXTUBATION), (1, MAINTAIN)):
            sel = [j for j, k in enumerate(keep) if ix["action"][k] == a]
            if not sel:
                continue
            pos = [int(ix["pos"][keep[j]]) for j in sel]
            exs = [self.asm.example(q, rng=None) for q in pos]
            with torch.no_grad():
                smp = self.f.sample_examples(exs, self.grid, cond, self.risk_n, self.seed + 17 * pi)
            for j, q, x in zip(sel, pos, smp):
                over, ok = self._over(q, postprocess_grid(x, self.grid.times, self.grid.variables))
                p[j] = float(over[ok].mean()) if ok.any() else np.nan
        out = {"h": [round(float(ix["h"][k]), 2) for k in keep], "every": self.risk_every, "n": self.risk_n,
               "p": [None if not np.isfinite(x) else round(float(x), 3) for x in p]}
        self.risk_cache[pi] = out
        print(f"급변 가능성: P{pi + 1} 시점 {len(keep)}개, 표본 {self.risk_n}개, {time.time() - t:.0f}s", flush=True)
        return out

    def __call__(self, pi: int, h: float, action: int | None) -> dict:
        from .export import postprocess_grid, summarize
        from .forecaster import EXTUBATION, MAINTAIN

        ix = self.index[pi]
        if not len(ix["h"]):
            return {"error": "이 입실에는 예측 시점(침습 환기 중 코호트 t₀)이 없습니다."}
        k = int(np.argmin(np.abs(ix["h"] - h)))
        if abs(ix["h"][k] - h) > 1.0:
            return {"error": f"입실 후 {h:.1f}시간은 예측 시점(침습 환기 중 코호트 t₀)이 아닙니다. "
                             f"가장 가까운 시점: 입실 후 {ix['h'][k]:.1f}시간"}
        a = int(ix["action"][k]) if action is None else int(action)
        key = (pi, k, a)
        if key in self.cache:
            return self.cache[key]
        pos = int(ix["pos"][k])
        ex = self.asm.example(pos, rng=None)
        with torch.no_grad():
            smp = self.f.sample_examples([ex], self.grid, EXTUBATION if a == 0 else MAINTAIN, self.n, self.seed + pos)[0]
        pp = postprocess_grid(smp, self.grid.times, self.grid.variables)
        summ = summarize(pp, self.grid.variables, 0)
        over, ok = self._over(pos, pp)
        # 예시 경로: 급변한 표본을 먼저(최대 절반), 나머지는 급변하지 않은 표본
        ia, ib = np.flatnonzero(over), np.flatnonzero(ok & ~over)
        na = min(len(ia), self.n_paths // 2)
        pick = list(ia[:na]) + list(ib[: self.n_paths - na])
        rr = lambda a: [None if not np.isfinite(x) else round(float(x), 2) for x in a]  # noqa: E731
        paths = [{"abrupt": bool(over[q]),
                  "vitals": {LABEL.get(v, (v, ""))[0]: rr(pp[q, :, self.vi[v]]) for v in self.ref.vars if v in self.vi}}
                 for q in pick]
        death = summ.get("death", {}).get("p") or []
        out = {"t0": round(float(ix["h"][k]), 2), "action": a, "observed": int(ix["action"][k]), "n": self.n,
               "times": [float(t) for t in self.grid.times],
               "vitals": {LABEL.get(v, (v, ""))[0]: {q: summ[v][q] for q in ("q10", "q50", "q90")}
                          for v in self.ref.vars if v in summ},
               "support": summ.get("support_state", {}).get("dist"),
               "death_24h": death[-1] if death else None,
               "p_abrupt": round(float(over[ok].mean()), 3) if ok.any() else None,
               "n_abrupt": int(over.sum()), "paths": paths}
        self.cache[key] = out
        print(f"예측: P{pi + 1} 입실 후 {ix['h'][k]:.1f}h, {'발관' if a == 0 else '유지'} 조건, 표본 {self.n}개", flush=True)
        return out


def serve(page: str, fc: Forecasting, port: int) -> None:
    """127.0.0.1에서만 받는다. GET / → 화면, GET /forecast?p=&h=&a= → JSON."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse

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
            if u.path == "/forecast":
                q = parse_qs(u.query)
                try:
                    pi, h = int(q["p"][0]), float(q["h"][0])
                    a = q.get("a", [""])[0]
                    res = fc(pi, h, int(a) if a in ("0", "1") else None)
                except (KeyError, ValueError, IndexError) as e:
                    res = {"error": f"잘못된 요청: {e}"}
                return self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
            if u.path == "/risk":
                try:
                    res = fc.risk(int(parse_qs(u.query)["p"][0]))
                except (KeyError, ValueError, IndexError) as e:
                    res = {"error": f"잘못된 요청: {e}"}
                return self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
            return self._send(404, b"not found", "text/plain")

        def log_message(self, *a):  # 요청마다 출력하지 않는다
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
    ap = argparse.ArgumentParser(description="급변 점수 살펴보기(ICU 입실 전체 시간축, --serve면 시점별 24시간 생성)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=30, help="환자 수(환자당 입실 하나)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run", default="re_v20", help="체크포인트(--serve면 생성 모델, 아니면 출력 변수 부호만 빌림)")
    ap.add_argument("--serve", action="store_true", help="로컬 서버를 띄워 누른 시점의 24시간 예측을 생성")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--samples", type=int, default=100, help="--serve: 누른 시점의 생성 표본 수")
    ap.add_argument("--risk-samples", type=int, default=50, help="--serve: 급변 가능성 띠의 시점마다 표본 수")
    ap.add_argument("--risk-every", type=float, default=2.0, help="--serve: 급변 가능성 띠의 시점 간격(h)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--out", default=None, help="기본: outputs/review/abrupt_view_<split>.html")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    from tqdm import tqdm

    from ventflow.features.dataset import NS

    from .context import ReviewContext
    from .scenarios import abrupt_setup

    ctx = ReviewContext(Path(args.m1), Path(args.m2), args.seed)
    f = None
    if args.serve:
        from ventflow.config import seed_everything, select_device

        from .forecaster import load_forecaster

        seed_everything(args.seed)
        f = load_forecaster(PROJECT_ROOT / "outputs" / args.run, select_device(args.device))
    asm = ctx.assembler(f.fs if f is not None else load_feature_space(args.run))
    ref, thr = abrupt_setup(ctx, asm, args.seed)
    stay_ids = pick_stays(ctx.cases, args.split, args.n, np.random.default_rng(args.seed))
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
    meta = {"split": args.split, "n": len(recs), "seed": args.seed, "thr": round(thr, 3), "hours": int(ref.hours),
            "vars": [LABEL.get(v, (v, ""))[0] for v in ref.vars], "states": STATES,
            "serve": bool(args.serve), "run": args.run}
    out = Path(args.out) if args.out else PROJECT_ROOT / "outputs" / "review" / f"abrupt_view_{args.split}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"meta": meta, "patients": recs}, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace('"__DATA__"', data)
    if args.serve:
        serve(page, Forecasting(f, ctx, asm, ref, thr, index, args.samples, args.seed,
                                risk_n=args.risk_samples, risk_every=args.risk_every), args.port)
        return 0
    out.write_text(page, encoding="utf-8")
    print(f"저장: {out} (환자 단위 자료, 로컬에서만 열 것)")
    return 0


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>급변 점수 살펴보기</title>
<style>
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--empty:#f0f0f0;--series-1:#257de0;--forecast:#f47230;--flag:#dc3c3d;--sel:#e9f2fd}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--empty:#242424;--series-1:#338ced;--forecast:#e76624;--sel:#1d2a3a}}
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
.tl{display:flex;align-items:flex-start}
.tl .lab{flex:none}
.tl .sc{flex:1;overflow-x:auto;overflow-y:hidden;min-width:0}
.tl .sc svg{display:block}
.fcbox{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;margin:10px 0 0;padding:8px 10px;border-radius:6px;background:var(--empty);font-size:12px}
.fcbox button{font:inherit;padding:2px 10px;border-radius:5px;border:1px solid var(--axis);background:var(--surface-1);color:var(--text-primary);cursor:pointer}
.fcbox button.on{border-color:var(--forecast);box-shadow:inset 0 0 0 1px var(--forecast)}
.fcbox .msg{color:var(--text-secondary)}
</style></head><body><div class="viz-root"><div class="wrap">
<div><h1>급변 점수</h1><p id="sub"></p><div class="list" id="list"></div></div>
<div class="panel" id="panel"></div></div><div id="tip"></div></div>
<script>
const DATA = "__DATA__";
const M = DATA.meta, NS = "http://www.w3.org/2000/svg", tip = document.getElementById("tip");
// 순차 램프(파랑, 연→진): 급변 점수 A, 변수별 |z|. 호흡 지원 상태는 순서형(회색 → 주황 계열 4단계)
// 어두운 화면에서는 작은 값이 배경 쪽(어두운 색)으로 물러나도록 램프를 뒤집는다
const DARK = matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light";
const BLUE = DARK ? ["#0e3d7e","#1757ac","#2370cd","#338ced","#6aabf1","#9dc8f7","#cce3fd"]
                  : ["#cce3fd","#9dc8f7","#6aabf1","#338ced","#2370cd","#1757ac","#0e3d7e"];
const SUP = ["var(--empty)","#fbd3bc","#f6a171","#e76624","#a8400f"];
// 두 번째 순차 맥락(급변 가능성 = 생성 급변 확률)은 주황 한 색 램프
const ORANGE = DARK ? ["#5a2408","#7a2e0a","#a8400f","#d65a1c","#f47230","#f8a578","#fbc6a6"]
                    : ["#fde3d4","#fbc6a6","#f8a578","#f47230","#d65a1c","#a8400f","#7a2e0a"];
const PMAX = 0.5;  // 급변 가능성 색 척도 0 ~ 50%(넘으면 가장 진한 색)
function oramp(v){if(v==null)return "var(--empty)";return ORANGE[Math.min(ORANGE.length-1,Math.floor(ORANGE.length*Math.max(0,v)/PMAX))]}
function el(tag,a,p){const e=document.createElementNS(NS,tag);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function fmt(x,d=1){return x==null?"–":(+x).toFixed(d)}
function ramp(v,max){if(v==null)return "var(--empty)";const i=Math.min(BLUE.length-1,Math.floor(BLUE.length*Math.max(0,v)/max));return BLUE[i]}
function hhmm(h){const d=Math.floor(h/24),r=h-24*d;return (d?`${d}일 `:"")+`${r.toFixed(r%1?1:0)}시간`}

const AMAX = M.thr*2;   // 색 척도: 0 ~ 문턱의 2배(넘으면 가장 진한 색)
const ZMAX = 4;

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

function show(i){
  document.querySelectorAll(".item").forEach(e=>e.classList.remove("on"));document.getElementById("it"+i).classList.add("on");
  const p=DATA.patients[i], P=document.getElementById("panel");P.innerHTML="";
  P.insertAdjacentHTML("beforeend",`<h1>${p.id}</h1><p>ICU 입실 ${hhmm(p.los_h)}${p.died?" (사망)":""}, 코호트 사례 ${p.n_cases}개.
   가로축 = 입실 후 시간. 매시간 t를 기준으로 t 전 ${M.hours}시간과 후 ${M.hours}시간을 비교한 급변 점수.</p>
   <div class="legend"><span>급변 점수 A <span class="sw" style="background:${BLUE[0]}"></span>…<span class="sw" style="background:${BLUE[6]}"></span> 0 → ${fmt(AMAX,1)}+</span>
   <span><span class="sw" style="background:var(--flag)"></span>문턱 초과(급변)</span>
   ${M.states.map((s,k)=>`<span><span class="sw" style="background:${SUP[k]};outline:1px solid var(--grid)"></span>${s}</span>`).join("")}
   <span><svg width="14" height="10"><line x1="7" x2="7" y1="0" y2="10" stroke="var(--text-primary)" stroke-dasharray="2 2"/></svg>발관(코호트 t₀)</span>
   <span><span class="sw" style="background:var(--text-secondary);height:4px"></span>예측 가능 시점</span>
   ${M.serve?`<span>급변 가능성(직후 6시간 급변 확률) <span class="sw" style="background:${ORANGE[0]}"></span>…<span class="sw" style="background:${ORANGE[6]}"></span> 0 → ${Math.round(100*PMAX)}%+</span>
   <span><svg width="16" height="8"><line x1="0" x2="16" y1="4" y2="4" stroke="var(--flag)" stroke-width="1.5"/></svg>급변한 표본 경로</span>`:""}
   ${M.serve?`<span><span class="sw" style="background:var(--forecast);opacity:.35"></span><svg width="16" height="8"><line x1="0" x2="16" y1="4" y2="4" stroke="var(--forecast)" stroke-width="2"/></svg>예측 10–90% · 중앙값</span>`:""}</div>`);
  const ov=draw(P,p,true), dt=draw(P,p,false);
  if(!M.serve)P.insertBefore(Object.assign(document.createElement("p"),{className:"fcbox",
    textContent:"24시간 예측은 이 파일에서는 되지 않는다. python -m ventflow.review.abrupt_view --serve 로 서버를 띄우고 http://127.0.0.1:8765 를 연다."}),dt.title);
  if(M.serve){
    const box=document.createElement("div");box.className="fcbox";
    box.innerHTML=`<b>24시간 예측</b><span>조건</span><button data-a="">관찰 전략</button><button data-a="0">발관</button><button data-a="1">유지</button><span class="msg">${p.cohort_h.length?"시간축을 누르면 가장 가까운 예측 가능 시점(회색 띠)에서 24시간을 생성한다":"이 입실에는 예측 가능 시점(침습 환기 중 코호트 t₀)이 없다"}</span>`;
    P.insertBefore(box,dt.title);
    FC={p,i,dt,box,h:null,a:null};
    box.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{FC.a=b.dataset.a===""?null:+b.dataset.a;if(FC.h!=null)forecast()}));
    markButtons();
    loadRisk(p,i,[ov,dt]);
    dt.hit.style.cursor="crosshair";
    dt.hit.addEventListener("click",ev=>{const r=dt.svg.getBoundingClientRect();pickTime((ev.clientX-r.left-dt.PAD/2)/dt.pxh)});
    ov.hit.addEventListener("click",ev=>{const r=ov.svg.getBoundingClientRect();pickTime((ev.clientX-r.left-ov.PAD/2)/ov.pxh)});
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

function draw(P,p,fit){
  // fit: 입실 전체를 한 폭에(개요). 아니면 보이는 폭 = 48시간, 긴 입실은 가로 스크롤(상세). 행 이름은 왼쪽 고정
  const LW=78, VIEW_H=48, n=p.grid.length, T1=Math.max(1,p.los_h);
  const title=document.createElement("div");P.appendChild(title);
  title.insertAdjacentHTML("beforeend",`<h3 style="font-size:13px;margin:14px 0 4px">${fit?"입실 전체":"48시간 상세"}</h3>`
    +`<p style="font-size:12px">${fit?(M.serve?"사각형 = 아래 상세 화면이 보는 구간. 누르면 그 시각으로 이동하고 24시간 예측을 생성":"사각형 = 아래 상세 화면이 보는 구간. 누르면 그 시각으로 이동"):(T1>VIEW_H?`보이는 폭 = 2일. 가로로 스크롤해 입실 전체(${hhmm(p.los_h)})를 본다`:"보이는 폭 = 2일")}</p>`);
  const tl=document.createElement("div");tl.className="tl";P.appendChild(tl);
  const lab=el("svg",{width:LW,height:10,class:"lab"},tl);
  const sc=document.createElement("div");sc.className="sc";tl.appendChild(sc);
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
  rowLabel("급변",y-1,hF+2); y+=hF+(M.serve?(fit?7:5):8);
  let riskY=null; const hR=fit?8:12;
  if(M.serve){riskY=y;rowLabel("급변 가능성",y,hR,true);y+=hR+8}
  // ② 변수별 |z|
  const hz=fit?8:11; Object.entries(p.zvar).forEach(([v,zs])=>{rowLabel(v,y,hz);
    zs.forEach((z,k)=>el("rect",{x:x(p.grid[k])-cw/2,y,width:cw+0.4,height:hz,fill:ramp(z,ZMAX)},svg));y+=hz+2});
  y+=6;
  // ③ 호흡 지원 상태
  const hs=fit?10:14; rowLabel("호흡 지원",y,hs,true);
  p.support.forEach((s,k)=>el("rect",{x:x(p.grid[k]),y,width:cw+0.4,height:hs,fill:SUP[s]},svg));
  y+=hs+(fit?5:7);
  // 예측 가능 시점(코호트 t₀: 침습 환기 중)
  rowLabel("예측 가능",y-3,9); p.cohort_h.forEach(h=>el("rect",{x:x(h)-cw/2,y,width:cw+0.4,height:3,fill:"var(--text-secondary)"},svg));
  y+=3+(fit?6:9);
  let fcSupY=null;
  if(!fit&&M.serve){fcSupY=y;rowLabel("예측 지원",y,hs);y+=hs+6}
  y+=4;
  const rows={};
  // ④ 바이탈(세로 척도는 입실 전체의 최소·최대)
  const hv=fit?34:62, vit=Object.values(p.vitals);
  vit.forEach(v=>{
    const xs=v.x; if(!xs.length)return; let lo=Math.min(...xs),hi=Math.max(...xs); if(hi-lo<1e-6){lo-=1;hi+=1}
    const yy=y, yv=a=>yy+hv*(1-(Math.max(lo,Math.min(hi,a))-lo)/(hi-lo));
    rows[v.label]={yy,hv,yv};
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
  function near(v,h){let best=null,bd=1.5;v.t.forEach((t,k)=>{const dd=Math.abs(t-h);if(dd<bd){bd=dd;best=v.x[k]}});return best}
  hit.addEventListener("mousemove",ev=>{
    const r=svg.getBoundingClientRect(), h=Math.max(0,Math.min(T1,(ev.clientX-r.left-PAD/2)/pxh));
    const k=Math.max(0,Math.min(n-1,Math.round(h)));cross.setAttribute("x1",x(h));cross.setAttribute("x2",x(h));cross.setAttribute("opacity",1);
    const a=p.A[k], zs=Object.entries(p.zvar).map(([v,z])=>[v,z[k]]).filter(e=>e[1]!=null).sort((u,w)=>w[1]-u[1]);
    const inFc=FC&&FC.res&&FC.p===p&&!fit&&h>FC.res.t0&&h<=FC.res.t0+24, j=inFc?Math.min(23,Math.max(0,Math.round(h-FC.res.t0)-1)):-1;
    tip.innerHTML=`<b>입실 후 ${hhmm(h)}</b>`+(inFc?`<span class="k"> · 예측 ${j+1}시간째(${FC.res.action?"유지":"발관"})</span>`:"")+`<br><span class="k">급변 점수 A</span> ${fmt(a,2)}${a!=null&&a>M.thr?" · <b>급변</b>":""}`
      +(zs.length?`<br><span class="k">가장 큰 변화</span> ${zs.slice(0,2).map(e=>`${e[0]} |z| ${fmt(e[1],1)}`).join(", ")}`:"")
      +(RISK&&RISK.p===p&&RISK.res?(()=>{const R=RISK.res;let b=-1,bd=R.every/2+0.6;R.h.forEach((t,q)=>{const d=h-t;if(d>=-0.6&&d<bd){bd=d;b=q}});
         return b<0?"":`<br><span class="k">급변 가능성</span> ${R.p[b]==null?"–":Math.round(100*R.p[b])+"%"} <span class="k">(${hhmm(R.h[b])} 시점, 직후 6시간 급변)</span>`})():"")
      +`<br><span class="k">호흡 지원</span> ${M.states[p.support[k]]}`
      +vit.map(v=>{const b=near(v,h);const f=inFc&&FC.res.vitals[v.label];
        const fs=f&&f.q50[j]!=null?` <span class="k">예측</span> ${fmt(f.q50[j],1)} (${fmt(f.q10[j],1)}–${fmt(f.q90[j],1)})`:"";
        return b==null&&!fs?"":`<br><span class="k">${v.label}</span> ${b==null?"–":fmt(b,1)} ${v.unit}${fs}`}).join("")
      +(inFc&&FC.res.support&&FC.res.support[j]?`<br><span class="k">예측 지원</span> ${FC.res.support[j].map((q,s)=>q>=0.05?`${M.states[s]} ${Math.round(100*q)}%`:"").filter(Boolean).join(", ")}`:"");
    tip.style.display="block";const tx=ev.clientX+14;tip.style.left=(tx+260>innerWidth?ev.clientX-270:tx)+"px";tip.style.top=(ev.clientY+12)+"px"});
  hit.addEventListener("mouseleave",()=>{tip.style.display="none";cross.setAttribute("opacity",0)});
  return {svg,sc,hit,x,pxh,PAD,y,rows,fcSupY,hs,title,riskY,hR,fit};
}

// ----------------------------------------------------------------------------- 24시간 예측(--serve)
let FC=null, RISK=null;
function loadRisk(p,i,views){
  RISK={p,res:null};const want=RISK;
  if(!p.cohort_h.length){views.forEach(v=>{el("text",{x:v.x(0)+4,y:v.riskY+v.hR-2},v.svg).textContent="예측 가능 시점 없음"});return}
  const marks=views.map(v=>{const t=el("text",{x:v.x(p.cohort_h[0])+4,y:v.riskY+v.hR-2,style:"fill:var(--forecast)"},v.svg);t.textContent="급변 가능성 계산 중… (처음 한 번, 수십 초)";return t});
  fetch(`/risk?p=${i}`).then(r=>r.json()).then(res=>{
    if(want!==RISK)return;marks.forEach(m=>m.remove());
    if(res.error){views.forEach(v=>{el("text",{x:v.x(0)+4,y:v.riskY+v.hR-2},v.svg).textContent=res.error});return}
    RISK.res=res;
    views.forEach(v=>{const g=el("g",{});v.svg.insertBefore(g,v.hit);
      res.h.forEach((t,q)=>el("rect",{x:v.x(t),y:v.riskY,width:Math.max(0.6,v.pxh*res.every)+0.3,height:v.hR,fill:oramp(res.p[q])},g))});
  }).catch(e=>marks.forEach(m=>m.textContent="급변 가능성을 가져오지 못했다: "+e));
}
function markButtons(){FC.box.querySelectorAll("button").forEach(b=>b.classList.toggle("on",(b.dataset.a===""?null:+b.dataset.a)===FC.a))}
function pickTime(h){
  // 누른 시각에서 가장 가까운 예측 가능 시점(코호트 t₀)으로 맞춘다
  const c=FC.p.cohort_h, msg=FC.box.querySelector(".msg");
  if(!c.length){msg.textContent="이 입실에는 예측 가능 시점(침습 환기 중 코호트 t₀)이 없다";return}
  let best=c[0];for(const t of c)if(Math.abs(t-h)<Math.abs(best-h))best=t;
  FC.snap=Math.abs(best-h)>1?h:null; FC.h=best; forecast();
}
function forecast(){
  markButtons();
  const msg=FC.box.querySelector(".msg"), dt=FC.dt, want=FC, h=FC.h;
  // 누른 자리에 바로 표시하고, 그 시점이 상세 화면 밖이면 보이게 옮긴다
  const pend=dt.svg.querySelector("g.pend");if(pend)pend.remove();
  const g0=el("g",{class:"pend"});dt.svg.insertBefore(g0,dt.hit);
  el("line",{x1:dt.x(h),x2:dt.x(h),y1:2,y2:dt.y-14,stroke:"var(--forecast)","stroke-width":2,"stroke-dasharray":"4 3"},g0);
  el("text",{x:dt.x(h)+5,y:14,style:"fill:var(--forecast);font-weight:600;font-size:12px"},g0).textContent="생성 중…";
  const vl=dt.sc.scrollLeft, vw=dt.sc.clientWidth;
  if(dt.x(h)<vl||dt.x(h+24)>vl+vw)dt.sc.scrollLeft=Math.max(0,dt.x(h-12));
  msg.innerHTML=`<b>입실 후 ${hhmm(h)}</b>에서 24시간 생성 중…`+(FC.snap!=null?` (누른 곳 ${hhmm(FC.snap)}에서 가장 가까운 예측 가능 시점)`:"");
  fetch(`/forecast?p=${FC.i}&h=${FC.h.toFixed(2)}&a=${FC.a==null?"":FC.a}`).then(r=>r.json()).then(res=>{
    if(want!==FC||h!==FC.h)return;
    g0.remove();
    const old=dt.svg.querySelector("g.fc");if(old)old.remove();
    if(res.error){FC.res=null;msg.textContent=res.error;return}
    FC.res=res;
    const nA=res.n_abrupt||0;
    msg.innerHTML=(FC.snap!=null?`누른 곳(${hhmm(FC.snap)})에서 가장 가까운 예측 가능 시점 · `:"")+`t₀ = 입실 후 ${hhmm(res.t0)} · 조건 <b>${res.action?"유지":"발관"}</b>${res.action===res.observed?" (관찰 전략)":` (관찰: ${res.observed?"유지":"발관"})`}`
      +` · 생성 급변 확률 <b>${res.p_abrupt==null?"–":Math.round(100*res.p_abrupt)+"%"}</b>`
      +` (급변 표본 ${nA}/${res.n})`
      +` · 24시간 사망 ${res.death_24h==null?"–":(100*res.death_24h).toFixed(1)+"%"}`
      +` · 가는 선 = 표본 경로 ${(res.paths||[]).length}개(빨강 = 급변한 표본)`;
    const g=el("g",{class:"fc"});dt.svg.insertBefore(g,dt.hit);
    const xs=res.times.map(t=>dt.x(res.t0+t));
    el("rect",{x:dt.x(res.t0),y:2,width:dt.x(res.t0+24)-dt.x(res.t0),height:dt.y-16,fill:"var(--forecast)",opacity:0.06},g);
    el("line",{x1:dt.x(res.t0),x2:dt.x(res.t0),y1:2,y2:dt.y-14,stroke:"var(--forecast)","stroke-width":1.5},g);
    // 예시 표본 경로(급변하지 않은 표본은 회색, 급변한 표본은 빨강). 범위·중앙값 아래에 깐다
    (res.paths||[]).slice().sort((a,b)=>a.abrupt-b.abrupt).forEach(pth=>{
      for(const [lab,vals] of Object.entries(pth.vitals)){const r=dt.rows[lab];if(!r)continue;let d="";
        vals.forEach((v,k)=>{if(v==null)return;d+=(d?"L":"M")+xs[k].toFixed(1)+" "+r.yv(v).toFixed(1)+" "});
        if(d)el("path",{d,fill:"none",stroke:pth.abrupt?"var(--flag)":"var(--text-secondary)","stroke-width":pth.abrupt?1.4:0.8,
          opacity:pth.abrupt?0.95:0.5,"stroke-linejoin":"round"},g)}});
    for(const [lab,f] of Object.entries(res.vitals)){const r=dt.rows[lab];if(!r)continue;
      let up="",dn="",md="";
      xs.forEach((xx,k)=>{if(f.q10[k]==null)return;up+=(up?"L":"M")+xx.toFixed(1)+" "+r.yv(f.q90[k]).toFixed(1)+" "});
      for(let k=xs.length-1;k>=0;k--){if(f.q10[k]==null)continue;dn+="L"+xs[k].toFixed(1)+" "+r.yv(f.q10[k]).toFixed(1)+" "}
      xs.forEach((xx,k)=>{if(f.q50[k]==null)return;md+=(md?"L":"M")+xx.toFixed(1)+" "+r.yv(f.q50[k]).toFixed(1)+" "});
      if(up)el("path",{d:up+dn+"Z",fill:"var(--forecast)",opacity:0.28},g);
      if(md)el("path",{d:md,fill:"none",stroke:"var(--forecast)","stroke-width":2,"stroke-linejoin":"round"},g)}
    if(res.support&&dt.fcSupY!=null)res.support.forEach((dist,k)=>{if(!dist)return;let yy=dt.fcSupY;
      for(let s=4;s>=0;s--){const hh=dt.hs*(dist[s]||0);if(hh<=0)continue;
        el("rect",{x:xs[k]-dt.pxh,y:yy,width:dt.pxh+0.4,height:hh,fill:SUP[s]},g);yy+=hh}});
  }).catch(e=>{g0.remove();msg.textContent="서버에 연결하지 못했습니다(--serve로 띄운 주소에서 열었는지 확인): "+e});
}
list(); show(0);
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
