"""처치를 지정한 생성(반사실 시나리오) 시연.

처치 사슬 모델(--treat-chain)은 p(Y | H, a) = Σ_T p(T | S, H, a) p(Y | S, T, H, a)로 처치 T를 생성한다. 처치를
모델이 뽑는 대신 지정하면(model.fixed_treat) "처치를 이렇게 하면 생리값이 어떻게 되는가"를 생성할 수 있다.
생리값만 생성하는 모델은 이 질문에 답할 수 없다.

시나리오(사례마다, 관찰된 전략으로 생성):
- 승압제: t₀에 승압제를 쓰던 사례. 24시간 내내 유지 대 중단(진정제는 t₀ 상태로 고정).
- 진정제: t₀에 진정제 지속 주입 중이던 사례. 24시간 내내 유지 대 중단(승압제는 t₀ 상태로 고정).
- 자연: 처치를 지정하지 않음(모델이 생성). 참고선.

세 시나리오는 같은 seed로 뽑는다. 상태 경로는 처치보다 먼저 같은 난수로 뽑히므로 시나리오끼리 같고, 연속값의
기저 잡음 z도 같다(공통 난수). 그래서 사례별 차이(중단 − 유지)는 처치 지정만의 효과다.

급변: 시나리오마다 생성 경과의 급변 경로 비율(features/abrupt.py, HR·MAP·SpO₂·RR·체온의 t₀ 전후 6시간 변화가
유지 사례 95백분위 초과)과 사례별 차이(중단 − 유지)를 낸다. 이전 구간은 실제 이력, 관찰 전략별로도 나눈다.
산출: outputs/review/scenarios_abrupt_<run>_<split>.csv와 화면의 표.

해석 한계: 이것은 관찰 자료로 학습한 모델이 "처치와 함께 관찰된 생리값"을 재현한 것이지 처치 효과의 인과 추정이
아니다(처치 결정의 교란). 또 사슬 순서상 처치는 호흡 지원 상태(재삽관 등)에 영향을 주지 못한다.

    python -m ventflow.review.scenarios --run strategy_v9
"""

from __future__ import annotations

import argparse
import html
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT

from .forecaster import EXTUBATION, MAINTAIN, QueryGrid, load_forecaster

KINDS = {
    "vasopressor": {"label": "승압제", "vars": ("map", "hr", "lactate", "ph", "rass", "gcs_motor")},
    "sedation": {"label": "진정제 지속 주입", "vars": ("rass", "gcs_motor", "rr", "hr", "map", "paco2")},
}
VAR_LABEL = {"map": "MAP (mmHg)", "hr": "HR (/분)", "lactate": "젖산 (mmol/L)", "ph": "pH", "rass": "RASS",
             "gcs_motor": "GCS 운동", "rr": "RR (/분)", "paco2": "PaCO₂ (mmHg)", "spo2": "SpO₂ (%)",
             "fio2": "FiO₂", "pao2": "PaO₂ (mmHg)", "temperature": "체온 (°C)"}
SCENARIOS = ("keep", "stop", "natural")
SC_LABEL = {"keep": "유지", "stop": "중단", "natural": "모델이 생성(지정 안 함)"}
BANDS = {"0-6h": (1, 6), "6-12h": (7, 12), "12-24h": (13, 24)}


def bits0(cases) -> tuple[np.ndarray, np.ndarray]:
    """t₀ 직전 창의 진정제·승압제 on/off(ventflow.data.treatments의 0번 비트)."""
    from ventflow.data.treatments import unpack_bits

    sed = np.array([unpack_bits(int(b))[0] for b in cases.tx_sedation_bits], dtype=int)
    vas = np.array([unpack_bits(int(b))[0] for b in cases.tx_vasopressor_bits], dtype=int)
    return sed, vas


def scenario_class(kind: str, sed0: int, vas0: int) -> dict[str, int]:
    """처치 범주(진정제 + 2·승압제): 유지·중단. 다른 처치는 t₀ 상태로 둔다."""
    if kind == "vasopressor":
        return {"keep": sed0 + 2, "stop": sed0}
    return {"keep": 1 + 2 * vas0, "stop": 2 * vas0}


def select(cases, split: str, kind: str, n_max: int, rng: np.random.Generator) -> np.ndarray:
    """분할 안에서 t₀에 그 처치를 쓰던 사례, 환자당 하나. 발관 관찰은 모두, 유지 관찰은 n_max개까지."""
    sed, vas = bits0(cases)
    on = vas if kind == "vasopressor" else sed
    pos = np.flatnonzero((cases.split == split).to_numpy() & (on == 1))
    out = []
    for action, cap in ((0, None), (1, n_max)):
        cand = pos[cases.action.to_numpy()[pos] == action]
        cand = cand[rng.permutation(len(cand))]
        _, first = np.unique(cases.subject_id.to_numpy()[cand], return_index=True)
        one = cand[np.sort(first)]
        out.append(one if cap is None else one[:cap])
    return np.concatenate(out)


def generate(f, examples, actions, fixed: list[int] | None, grid: QueryGrid, n: int, seed: int):
    """[B, n, T, V] 원래 단위. fixed: 사례별 처치 범주(24시간 고정) 또는 None(모델이 생성).
    같은 seed면 시나리오끼리 상태 경로·잡음이 같도록 사례를 같은 묶음·순서로 처리한다."""
    model = f.model
    out = np.full((len(examples), n, len(grid.times), len(grid.variables)), np.nan)
    bs = f.batch_size
    try:
        for s in range(0, len(examples), bs):
            chunk = examples[s : s + bs]
            a = actions[s : s + bs]
            for action, cond in ((0, EXTUBATION), (1, MAINTAIN)):
                idx = [k for k, x in enumerate(a) if x == action]
                if not idx:
                    continue
                sub = [chunk[k] for k in idx]
                model.fixed_treat = None if fixed is None else torch.tensor(
                    [[fixed[s + k]] * 24 for k in idx], dtype=torch.long, device=f.device)
                smp = f.sample_examples(sub, grid, cond, n, seed + s + 1000 * action)
                out[[s + k for k in idx]] = smp
    finally:
        model.fixed_treat = None
    return out


def summarize(arr: dict[str, np.ndarray], grid: QueryGrid, kind: str) -> tuple[pd.DataFrame, dict]:
    """사례별 표본 평균 → 시나리오별 시간 궤적(사례 평균)과 사례별 차이(중단 − 유지)의 시간대 평균·95% CI."""
    vi = {v: j for j, v in enumerate(grid.variables)}
    means = {}
    for sc, x in arr.items():
        x = x.copy()
        if "death" in vi:  # 사망 뒤 값은 빼고 평균
            dead = x[..., vi["death"]] >= 0.5
            x[dead] = np.nan
        with warnings.catch_warnings():  # 모든 표본이 사망 뒤인 칸은 NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            means[sc] = np.nanmean(x, axis=1)  # [B, T, V]
    rows, traj = [], {}
    for v in KINDS[kind]["vars"]:
        j = vi[v]
        d = means["stop"][:, :, j] - means["keep"][:, :, j]  # [B, T]
        traj[v] = {sc: [None if not np.isfinite(t) else round(float(t), 4)
                        for t in np.nanmean(means[sc][:, :, j], axis=0)] for sc in SCENARIOS}
        for band, (lo, hi) in BANDS.items():
            db = np.nanmean(d[:, lo - 1 : hi], axis=1)
            db = db[np.isfinite(db)]
            m, se = float(db.mean()), float(db.std(ddof=1) / np.sqrt(len(db))) if len(db) > 1 else float("nan")
            keep = np.nanmean(means["keep"][:, lo - 1 : hi, j])
            rows.append({"scenario": kind, "var": v, "band": band, "cases": len(db),
                         "keep_mean": round(float(keep), 4),
                         "stop_mean": round(float(np.nanmean(means["stop"][:, lo - 1 : hi, j])), 4),
                         "natural_mean": round(float(np.nanmean(means["natural"][:, lo - 1 : hi, j])), 4),
                         "diff_stop_minus_keep": round(m, 4),
                         "ci_lo": round(m - 1.96 * se, 4), "ci_hi": round(m + 1.96 * se, 4)})
    return pd.DataFrame(rows), traj


# ----------------------------------------------------------------------------- 급변(features/abrupt.py)
def abrupt_setup(ctx, asm, seed: int):
    """급변 점수 기준(모델에 없으면 학습 분할에서 맞춤)과 급변 문턱(유지 사례 A의 95백분위)."""
    from ventflow.features import abrupt as AB
    from ventflow.features.dataset import fit_abrupt_reference, sample_cases

    ref = asm.abrupt_ref
    if ref is None:
        ref = fit_abrupt_reference(asm, sample_cases(ctx.cases, "train", 4, np.random.default_rng(seed + 7)))
        print("급변 점수 기준: 모델에 없어 학습 분할에서 맞춤")
    return ref, float(np.interp(95.0, AB._P, ref.score_q[1]))


def abrupt_rates(x: np.ndarray, grid: QueryGrid, pres: list, ref, thr: float) -> np.ndarray:
    """[B, n, T, V] 생성 표본 → 사례별 급변 경로 비율 [B](A > thr인 표본 비율, 사망 뒤 값은 뺌).
    이전 구간 통계 pres[b]는 실제 이력(평가 evaluate.abrupt_compare와 같은 함수)."""
    from ventflow.features import abrupt as AB

    vi = {v: j for j, v in enumerate(grid.variables)}
    out = np.full(len(x), np.nan)
    for b in range(len(x)):
        xb = x[b].copy()
        if "death" in vi:
            xb[xb[..., vi["death"]] >= 0.5] = np.nan
        g = {v: xb[:, :, vi[v]] for v in AB.base_vars(ref.vars) if v in vi}
        A = ref.magnitude(AB.features_grid(pres[b], g, ref.hours, ref.vars))
        A = A[np.isfinite(A)]
        if len(A):
            out[b] = float(np.mean(A > thr))
    return out


def summarize_abrupt(rates: dict[str, np.ndarray], actual: np.ndarray, actions: np.ndarray, kind: str) -> pd.DataFrame:
    """관찰 전략별(전체·발관·유지): 실제 급변 비율, 시나리오별 생성 급변 비율, 사례별 차이(중단 − 유지)와 95% CI."""
    rows = []
    for grp, m in (("all", np.ones(len(actions), bool)), ("extubation", actions == 0), ("maintain", actions == 1)):
        d = rates["stop"][m] - rates["keep"][m]
        d = d[np.isfinite(d)]
        if len(d) < 10:
            rows.append({"scenario": kind, "observed": grp, "cases": "<10"})
            continue
        mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        a = actual[m]
        rows.append({"scenario": kind, "observed": grp, "cases": len(d),
                     "actual_over_rate": round(float(np.nanmean(a)), 3) if np.isfinite(a).sum() >= 10 else np.nan,
                     **{f"{sc}_over_rate": round(float(np.nanmean(rates[sc][m])), 3) for sc in SCENARIOS},
                     "diff_stop_minus_keep": round(mean, 3),
                     "ci_lo": round(mean - 1.96 * se, 3), "ci_hi": round(mean + 1.96 * se, 3)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 화면(SVG 작은 그림 여러 개)
_CSS = """
:root{--surface:#ffffff;--page:#f9f9f9;--ink:#191919;--ink2:#666666;--grid:#e6e6e6;
--keep:#257de0;--stop:#f47230;--natural:#8a8a8a}
@media (prefers-color-scheme: dark){:root{--surface:#191919;--page:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;
--grid:#2e2e2e;--keep:#338ced;--stop:#e76624;--natural:#8a8a8a}}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px}
h1{font-size:20px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 4px} p{color:var(--ink2);margin:4px 0}
.legend{display:flex;gap:18px;margin:10px 0;color:var(--ink2);font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{display:inline-block;width:18px;height:0;border-top:2px solid}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.card{background:var(--surface);border-radius:8px;padding:10px 12px}
.card h3{font-size:13px;font-weight:600;margin:0 0 2px}
.card .d{font-size:12px;color:var(--ink2);margin:0 0 4px}
svg text{fill:var(--ink2);font-size:10px}
table{border-collapse:collapse;background:var(--surface);font-size:12px;margin-top:8px}
th,td{padding:4px 8px;text-align:right;border-bottom:1px solid var(--grid)} th:first-child,td:first-child{text-align:left}
details{margin-top:10px}
"""


def _svg(traj: dict, var: str) -> str:
    W, H, L, R, T, B = 320, 150, 40, 8, 8, 22
    ys = [y for sc in SCENARIOS for y in traj[sc] if y is not None]
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.1 or abs(hi) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad
    x = lambda h: L + (h - 1) / 23 * (W - L - R)  # noqa: E731
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(VAR_LABEL.get(var, var))}">']
    for k in range(5):  # 가로 격자 + y 눈금
        v = lo + (hi - lo) * k / 4
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--grid)" stroke-width="1"/>')
        out.append(f'<text x="{L - 4}" y="{y(v) + 3:.1f}" text-anchor="end">{v:.3g}</text>')
    for h in (1, 6, 12, 18, 24):
        out.append(f'<text x="{x(h):.1f}" y="{H - 6}" text-anchor="middle">+{h}h</text>')
    for sc in ("natural", "keep", "stop"):
        pts = [(h + 1, v) for h, v in enumerate(traj[sc]) if v is not None]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(h):.1f},{y(v):.1f}" for i, (h, v) in enumerate(pts))
        dash = ' stroke-dasharray="4 3"' if sc == "natural" else ""
        out.append(f'<path d="{d}" fill="none" stroke="var(--{sc})" stroke-width="2"{dash}/>')
    for h in range(1, 25):  # 시각별 hover(브라우저 기본 tooltip): 넓은 투명 띠
        vals = ", ".join(f"{SC_LABEL[sc]} {traj[sc][h - 1]:.3g}" for sc in SCENARIOS if traj[sc][h - 1] is not None)
        x0 = x(h) - (W - L - R) / 46
        out.append(f'<rect x="{x0:.1f}" y="{T}" width="{(W - L - R) / 23:.1f}" height="{H - T - B}" fill="transparent">'
                   f'<title>+{h}h: {html.escape(vals)}</title></rect>')
    out.append("</svg>")
    return "".join(out)


def render(run: str, sections: list[dict], meta: dict) -> str:
    body = [f"<h1>처치를 지정한 생성 — {html.escape(run)}</h1>",
            "<p>같은 환자·같은 난수로 처치만 바꿔 생성한 24시간 평균 궤적(사례 평균, 사망 뒤 제외). "
            "관찰 자료로 학습한 모델의 재현이며 처치 효과의 인과 추정이 아니다.</p>",
            '<div class="legend">' + "".join(
                f'<span><i style="border-color:var(--{sc});{"border-top-style:dashed;" if sc == "natural" else ""}"></i>'
                f"{SC_LABEL[sc]}</span>" for sc in SCENARIOS) + "</div>"]
    for sec in sections:
        k = sec["kind"]
        body.append(f"<h2>{KINDS[k]['label']}: 24시간 유지 대 중단</h2>")
        body.append(f"<p>t₀에 {KINDS[k]['label']} 중이던 {meta['split']} 사례 {sec['n']}개"
                    f"(발관 관찰 {sec['n_ext']}, 유지 관찰 {sec['n'] - sec['n_ext']}), 사례당 표본 {meta['samples']}개. "
                    f"{'진정제' if k == 'vasopressor' else '승압제'}는 t₀ 상태로 고정.</p>")
        body.append('<div class="grid">')
        tab = sec["table"]
        for v in KINDS[k]["vars"]:
            r = tab[(tab["var"] == v) & (tab.band == "12-24h")].iloc[0]
            body.append(f'<div class="card"><h3>{html.escape(VAR_LABEL.get(v, v))}</h3>'
                        f'<p class="d">12–24h 중단 − 유지: {r.diff_stop_minus_keep:+.3g} '
                        f"(95% CI {r.ci_lo:+.3g} ~ {r.ci_hi:+.3g})</p>{_svg(sec['traj'][v], v)}</div>")
        body.append("</div>")
        ab = sec.get("abrupt")
        if ab is not None and len(ab):
            acols = [c for c in ("observed", "cases", "actual_over_rate", "keep_over_rate", "stop_over_rate",
                                 "natural_over_rate", "diff_stop_minus_keep", "ci_lo", "ci_hi") if c in ab]
            body.append("<p style='margin-top:12px'>급변 경로 비율(HR·MAP·SpO₂·RR·체온의 t₀ 전후 6시간 변화가 유지 사례 "
                        "95백분위 초과, 사례별 표본 비율의 평균). actual = 실제 경과.</p><table><tr>"
                        + "".join(f"<th>{c}</th>" for c in acols) + "</tr>"
                        + "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in acols) + "</tr>"
                                  for _, r in ab.iterrows()) + "</table>")
        cols = ["var", "band", "cases", "keep_mean", "stop_mean", "natural_mean", "diff_stop_minus_keep", "ci_lo", "ci_hi"]
        body.append("<details><summary>표로 보기</summary><table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
                    + "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in cols) + "</tr>"
                              for _, r in tab.iterrows()) + "</table></details>")
    body.append(f"<p style='margin-top:24px'>생성 {html.escape(meta['created'])}, seed {meta['seed']}</p>")
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>처치 시나리오 — {html.escape(run)}</title><style>{_CSS}</style></head><body><main>"
            + "".join(body) + "</main></body></html>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="처치를 지정한 생성(반사실 시나리오) 시연")
    ap.add_argument("--run", default="strategy_v9", help="처치 사슬 모델(--treat-chain) 실행 이름")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--max-maintain", type=int, default=200, help="시나리오마다 유지 관찰 사례 수 상한(발관 관찰은 모두)")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    from tqdm import tqdm

    from .context import ReviewContext

    seed_everything(args.seed)
    device = select_device(args.device)
    f = load_forecaster(PROJECT_ROOT / "outputs" / args.run, device)
    if getattr(f.model, "treats", None) is None:
        raise SystemExit(f"{args.run}은 처치 사슬 모델이 아닙니다(--treat-chain으로 학습한 모델이 필요).")
    ctx = ReviewContext(Path(args.m1), Path(args.m2), args.seed)
    if "tx_sedation_bits" not in ctx.cases:
        raise SystemExit("처치 자료가 없습니다. 먼저 python -m ventflow.data.treatments 를 실행하세요.")
    asm = ctx.assembler(f.fs)
    grid = QueryGrid.hourly(ctx.vars)
    sed0, vas0 = bits0(ctx.cases)
    ref, thr = abrupt_setup(ctx, asm, args.seed)
    rng = np.random.default_rng(args.seed)
    sections, tables, ab_tables = [], [], []
    for kind in KINDS:
        pos = select(ctx.cases, args.split, kind, args.max_maintain, rng)
        actions = ctx.cases.action.to_numpy()[pos].astype(int).tolist()
        exs = [asm.example(int(p), rng=None) for p in tqdm(pos, desc=f"{KINDS[kind]['label']} 사례", unit="사례")]
        cls = [scenario_class(kind, int(sed0[p]), int(vas0[p])) for p in pos]
        arr = {}
        for sc in SCENARIOS:
            t = time.time()
            fixed = None if sc == "natural" else [c[sc] for c in cls]
            arr[sc] = generate(f, exs, actions, fixed, grid, args.samples, args.seed)
            print(f"  {KINDS[kind]['label']} · {SC_LABEL[sc]}: {time.time() - t:.0f}s")
        tab, traj = summarize(arr, grid, kind)
        tables.append(tab)
        parts = [asm.abrupt_parts(int(p), ref.hours, ref.vars) for p in pos]
        A_act = ref.magnitude(np.stack([ft for _, ft in parts]))
        actual = np.where(np.isfinite(A_act), (A_act > thr).astype(float), np.nan)
        rates = {sc: abrupt_rates(arr[sc], grid, [pr for pr, _ in parts], ref, thr) for sc in SCENARIOS}
        ab = summarize_abrupt(rates, actual, np.asarray(actions), kind)
        ab_tables.append(ab)
        sections.append({"kind": kind, "n": len(pos), "n_ext": int(sum(a == 0 for a in actions)),
                         "table": tab, "traj": traj, "abrupt": ab})
        with pd.option_context("display.width", 200):
            print(tab.to_string(index=False))
            print(f"\n급변 경로 비율({KINDS[kind]['label']}, 변수 {'·'.join(ref.vars)}):")
            print(ab.to_string(index=False))
    out_dir = PROJECT_ROOT / "outputs" / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(out_dir / f"scenarios_{args.run}_{args.split}.csv", index=False)
    pd.concat(ab_tables).to_csv(out_dir / f"scenarios_abrupt_{args.run}_{args.split}.csv", index=False)
    meta = {"split": args.split, "samples": args.samples, "seed": args.seed, "created": time.strftime("%Y-%m-%d %H:%M")}
    page = out_dir / f"scenarios_{args.run}_{args.split}.html"
    page.write_text(render(args.run, sections, meta), encoding="utf-8")
    (out_dir / f"scenarios_{args.run}_{args.split}.json").write_text(
        json.dumps({"meta": meta, "traj": {s["kind"]: s["traj"] for s in sections}}, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
