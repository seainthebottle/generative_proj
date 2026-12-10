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
- 환자 단위 자료가 들어 있으므로 로컬에서만 연다(2.5). 화면에는 subject_id·날짜 대신 번호(P1, …)와 입실 후
  상대 시간만 넣는다.
"""

from __future__ import annotations

import argparse
import json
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


def stay_record(k: int, stay_id: int, ctx, stays: pd.DataFrame, vent, text, ref, thr: float) -> dict:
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
    r = lambda a, d=2: [None if not np.isfinite(x) else round(float(x), d) for x in a]  # noqa: E731
    return {"id": f"P{k + 1}", "los_h": round(los, 1), "died": bool(len(death) and death.iloc[0] <= outtime),
            "ext_t0": [round(float((pd.Timestamp(x) - intime) / pd.Timedelta(hours=1)), 2) for x in ext],
            "n_cases": int(len(cs)), "grid": grid.astype(int).tolist(), "A": r(A),
            "zvar": {LABEL.get(v, (v, ""))[0]: r(zvar[:, j], 1) for j, v in enumerate(ref.vars)},
            "support": [int(x) for x in st], "vitals": vit,
            "max_A": None if not np.isfinite(A).any() else round(float(np.nanmax(A)), 2),
            "hours_over": int(np.nansum(A > thr))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="급변 점수 살펴보기(ICU 입실 전체 시간축, 모델 추론 없음)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=30, help="환자 수(환자당 입실 하나)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run", default="re_v20", help="출력 변수 부호를 빌릴 체크포인트(모델은 쓰지 않음)")
    ap.add_argument("--out", default=None, help="기본: outputs/review/abrupt_view_<split>.html")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    from tqdm import tqdm

    from ventflow.features.dataset import NS

    from .context import ReviewContext
    from .scenarios import abrupt_setup

    ctx = ReviewContext(Path(args.m1), Path(args.m2), args.seed)
    asm = ctx.assembler(load_feature_space(args.run))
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
    recs = [stay_record(k, s, ctx, stays, vent, text, ref, thr)
            for k, s in enumerate(tqdm(stay_ids, desc="입실", unit="명"))]
    meta = {"split": args.split, "n": len(recs), "seed": args.seed, "thr": round(thr, 3), "hours": int(ref.hours),
            "vars": [LABEL.get(v, (v, ""))[0] for v in ref.vars], "states": STATES}
    out = Path(args.out) if args.out else PROJECT_ROOT / "outputs" / "review" / f"abrupt_view_{args.split}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"meta": meta, "patients": recs}, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(PAGE.replace('"__DATA__"', data), encoding="utf-8")
    print(f"저장: {out} (환자 단위 자료, 로컬에서만 열 것)")
    return 0


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>급변 점수 살펴보기</title>
<style>
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--empty:#f0f0f0;--series-1:#257de0;--flag:#dc3c3d;--sel:#e9f2fd}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--empty:#242424;--series-1:#338ced;--sel:#1d2a3a}}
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
   <span><svg width="14" height="10"><line x1="7" x2="7" y1="0" y2="10" stroke="var(--text-primary)" stroke-dasharray="2 2"/></svg>발관(코호트 t₀)</span></div>`);
  const ov=draw(P,p,true), dt=draw(P,p,false);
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
  P.insertAdjacentHTML("beforeend",`<h3 style="font-size:13px;margin:14px 0 4px">${fit?"입실 전체":"48시간 상세"}</h3>`
    +`<p style="font-size:12px">${fit?"사각형 = 아래 상세 화면이 보는 구간. 누르면 그 시각으로 이동":(T1>VIEW_H?`보이는 폭 = 2일. 가로로 스크롤해 입실 전체(${hhmm(p.los_h)})를 본다`:"보이는 폭 = 2일")}</p>`);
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
  rowLabel("급변",y-1,hF+2); y+=hF+8;
  // ② 변수별 |z|
  const hz=fit?8:11; Object.entries(p.zvar).forEach(([v,zs])=>{rowLabel(v,y,hz);
    zs.forEach((z,k)=>el("rect",{x:x(p.grid[k])-cw/2,y,width:cw+0.4,height:hz,fill:ramp(z,ZMAX)},svg));y+=hz+2});
  y+=6;
  // ③ 호흡 지원 상태
  const hs=fit?10:14; rowLabel("호흡 지원",y,hs,true);
  p.support.forEach((s,k)=>el("rect",{x:x(p.grid[k]),y,width:cw+0.4,height:hs,fill:SUP[s]},svg));
  y+=hs+12;
  // ④ 바이탈(세로 척도는 입실 전체의 최소·최대)
  const hv=fit?34:62, vit=Object.values(p.vitals);
  vit.forEach(v=>{
    const xs=v.x; if(!xs.length)return; let lo=Math.min(...xs),hi=Math.max(...xs); if(hi-lo<1e-6){lo-=1;hi+=1}
    const yy=y, yv=a=>yy+hv*(1-(a-lo)/(hi-lo));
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
    tip.innerHTML=`<b>입실 후 ${hhmm(h)}</b><br><span class="k">급변 점수 A</span> ${fmt(a,2)}${a!=null&&a>M.thr?" · <b>급변</b>":""}`
      +(zs.length?`<br><span class="k">가장 큰 변화</span> ${zs.slice(0,2).map(e=>`${e[0]} |z| ${fmt(e[1],1)}`).join(", ")}`:"")
      +`<br><span class="k">호흡 지원</span> ${M.states[p.support[k]]}`
      +vit.map(v=>{const b=near(v,h);return b==null?"":`<br><span class="k">${v.label}</span> ${fmt(b,1)} ${v.unit}`}).join("");
    tip.style.display="block";const tx=ev.clientX+14;tip.style.left=(tx+260>innerWidth?ev.clientX-270:tx)+"px";tip.style.top=(ev.clientY+12)+"px"});
  hit.addEventListener("mouseleave",()=>{tip.style.display="none";cross.setAttribute("opacity",0)});
  return {svg,sc,hit,x,pxh,PAD,y};
}
list(); show(0);
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
