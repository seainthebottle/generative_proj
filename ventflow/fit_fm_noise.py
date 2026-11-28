"""FM 상관 base noise(--fm-noise gp)의 모수 추정.

학습한 FM mix 모델의 평균 head로 학습 분할의 조건부 잔차 e = (y − μ) − m(h)를 계산하고, 같은 사례·같은 변수의
질의 짝에서 잔차 상관을 시간 차이 Δt 구간별로 모은 뒤, 변수마다
    corr(Δt) = (1 − η_v)·[ρ_v + (1 − ρ_v)·exp(−Δt / ℓ_v)]   (Δt > 0)
를 짝 수 가중 최소제곱(격자 탐색)으로 맞춘다. η_v는 질의마다 독립인 변동(nugget, 측정 잡음처럼 바로 옆 시각끼리도
상관이 1보다 작은 부분)의 비율, ρ_v는 이력으로 설명되지 않고 24시간 내내 함께 움직이는 성분의 비율, ℓ_v는 단기
변동의 기억 길이(h)다. strategy_v13 잔차에서 nugget 없는 2모수 곡선은 Δt → 0에서 상관 1을 강제해, 바로 옆 시각
상관이 0.4–0.7인 HR·MAP·SpO₂·RR에서 맞춤 오차가 0.06–0.07이었다(nugget을 두면 0.01 안팎). 환자 사이 차이가 아니라 이력이 주어진 뒤 남는 상관을 맞추려고 평균 head 잔차를 쓴다.

    python -m ventflow.fit_fm_noise --run strategy_v13          # outputs/strategy_v13/fm_noise.json
    python -m ventflow.train ... --fm-noise gp --fm-noise-params outputs/strategy_v13/fm_noise.json

--cross를 주면 변수 사이 상관도 추정한다. 같은 사례의 서로 다른 변수 짝(Δt ≤ 6h, 같은 시각 포함)에서 잔차 상관을
구간별로 모아 c_vw·exp(−Δt/ℓ_c)를 맞추고(ℓ_c는 모든 짝 공통), Σ = (1 − s)·[같은 변수 GP] + s·R·exp(−Δt/ℓ_c)가 되도록
s(전역 비중)와 R(대각 1, 양의 준정부호)을 정한다. 같은 변수 곡선은 변수 간 성분 s·exp(−Δt/ℓ_c)를 빼고 (1 − s)로 나눈
상관에 맞춘다. --no-nugget이면 nugget 없는 2모수 곡선으로 맞춘다.

    python -m ventflow.fit_fm_noise --run strategy_v13 --cross --no-nugget --out outputs/strategy_v13/fm_noise_cross.json

짝이 --min-pairs보다 적은 변수는 η = 0, ρ = 0, ℓ = 1e-3(사실상 독립, iid와 같음)으로 둔다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT

DT_EDGES = np.array([0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 24.01])  # Δt 구간(h): (lo, hi]
RHO_GRID = np.linspace(0.0, 0.95, 96)
ELL_GRID = np.geomspace(0.1, 100.0, 121)
NUG_GRID = np.linspace(0.0, 0.9, 46)
INDEPENDENT = {"nugget": 0.0, "rho": 0.0, "ell": 1e-3}
XDT_EDGES = np.array([-1e-9, 0.5, 1.5, 3.0, 6.0])  # 변수 간 짝의 Δt 구간(h): (lo, hi], 첫 구간은 같은 시각 포함
XELL_GRID = np.geomspace(0.1, 24.0, 61)
MAX_CROSS_SCALE = 0.9


def _standardize(cases, n_vars):
    allv = np.concatenate([c[1] for c in cases]) if cases else np.zeros(0, int)
    alle = np.concatenate([c[2] for c in cases]) if cases else np.zeros(0)
    mean, sd = np.zeros(n_vars), np.ones(n_vars)
    for v in range(n_vars):
        x = alle[allv == v]
        if len(x) > 1:
            mean[v], sd[v] = x.mean(), x.std() or 1.0
    return mean, sd


def cross_pair_table(cases: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_vars: int) -> dict[tuple[int, int], list[dict]]:
    """사례별 (time, var, e) → 변수 짝 (v, w)(v < w) → Δt 구간별 {dt, corr, n}. 같은 사례의 서로 다른 변수 짝, Δt ≤ 6h."""
    mean, sd = _standardize(cases, n_vars)
    nb = len(XDT_EDGES) - 1
    acc = np.zeros((n_vars * n_vars, nb, 7))
    for t, var, e in cases:
        z = (e - mean[var]) / sd[var]
        i, j = np.nonzero((var[:, None] < var[None, :]))
        if not len(i):
            continue
        dt = np.abs(t[i] - t[j])
        b = np.searchsorted(XDT_EDGES, dt, side="left") - 1
        ok = (b >= 0) & (b < nb)
        i, j, dt, b = i[ok], j[ok], dt[ok], b[ok]
        key = var[i] * n_vars + var[j]
        x, y = z[i], z[j]
        for col, val in ((0, np.ones_like(dt)), (1, dt), (2, x), (3, y), (4, x * x), (5, y * y), (6, x * y)):
            np.add.at(acc[:, :, col], (key, b), val)
    out = {}
    for key in range(n_vars * n_vars):
        v, w = divmod(key, n_vars)
        if v >= w:
            continue
        rows = []
        for k in range(nb):
            n, sdt, sx, sy, sxx, syy, sxy = acc[key, k]
            if n < 2:
                continue
            mx, my = sx / n, sy / n
            vx, vy = sxx / n - mx * mx, syy / n - my * my
            if vx <= 0 or vy <= 0:
                continue
            rows.append({"dt": sdt / n, "corr": (sxy / n - mx * my) / np.sqrt(vx * vy), "n": int(n)})
        if rows:
            out[(v, w)] = rows
    return out


def fit_cross(table: dict[tuple[int, int], list[dict]], n_vars: int, min_pairs: int) -> dict:
    """변수 간 상관 c_vw·exp(−Δt/ℓ_c)(ℓ_c 공통) → s, R. 짝이 min_pairs보다 적은 변수 짝은 c = 0.

    s는 R = I + C/s가 대각 1인 양의 준정부호가 되는 가장 작은 값(× 1.05, 최대 0.9)이다. 그러면 Σ의 변수 간 성분
    s·R·exp(−Δt/ℓ_c)가 맞춘 c_vw·exp(−Δt/ℓ_c)와 같다(s가 상한에 걸리면 비례해 줄어든다).
    """
    keys = [k for k, rows in table.items() if sum(r["n"] for r in rows) >= min_pairs]
    best = None
    for ell in XELL_GRID:
        sse, amp = 0.0, {}
        for k in keys:
            rows = table[k]
            n = np.array([r["n"] for r in rows], float)
            dt = np.array([r["dt"] for r in rows])
            c = np.array([r["corr"] for r in rows])
            e = np.exp(-dt / ell)
            a = float(np.clip((n * c * e).sum() / (n * e * e).sum(), -0.95, 0.95))
            amp[k] = a
            sse += float((n * (a * e - c) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, ell, amp)
    C = np.zeros((n_vars, n_vars))
    if best is None:
        return {"scale": 0.0, "ell": 1.0, "matrix": np.eye(n_vars), "amp": {}}
    for (v, w), a in best[2].items():
        C[v, w] = C[w, v] = a
    if not np.abs(C).max() > 0:
        return {"scale": 0.0, "ell": float(best[1]), "matrix": np.eye(n_vars), "amp": best[2]}
    s0 = max(-float(np.linalg.eigvalsh(C).min()), float(np.abs(C).max()))
    scale = min(1.05 * s0, MAX_CROSS_SCALE)
    R = np.eye(n_vars) + C / scale
    lam, U = np.linalg.eigh(R)
    if lam.min() < 1e-6:  # 상한에 걸린 경우 등: 가장 가까운 양의 정부호로 고친 뒤 대각을 1로
        R = U @ np.diag(np.maximum(lam, 1e-6)) @ U.T
        d = np.sqrt(np.diag(R))
        R = R / d[:, None] / d[None, :]
    return {"scale": float(scale), "ell": float(best[1]), "matrix": R, "amp": best[2]}


def pair_table(cases: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_vars: int) -> dict[int, list[dict]]:
    """사례별 (time, var, e)(흐름 질의만, e 유한) → 변수 번호 → Δt 구간별 {dt(평균), corr, n}.

    잔차는 변수마다 전체 평균·SD로 표준화한 뒤, 같은 사례·같은 변수의 서로 다른 질의 짝(순서 없는 짝)을 모은다.
    """
    mean, sd = _standardize(cases, n_vars)
    nb = len(DT_EDGES) - 1
    acc = np.zeros((n_vars, nb, 7))  # n, Σdt, Σx, Σy, Σx², Σy², Σxy
    for t, var, e in cases:
        for v in np.unique(var):
            m = var == v
            if m.sum() < 2:
                continue
            tv, zv = t[m], (e[m] - mean[v]) / sd[v]
            i, j = np.triu_indices(len(tv), k=1)
            dt = np.abs(tv[i] - tv[j])
            b = np.searchsorted(DT_EDGES, dt, side="left") - 1  # (lo, hi]
            ok = (b >= 0) & (b < nb) & (dt > 0)
            b, dt, x, y = b[ok], dt[ok], zv[i][ok], zv[j][ok]
            for col, val in ((0, np.ones_like(dt)), (1, dt), (2, x), (3, y), (4, x * x), (5, y * y), (6, x * y)):
                np.add.at(acc[v, :, col], b, val)
    out = {}
    for v in range(n_vars):
        rows = []
        for k in range(nb):
            n, sdt, sx, sy, sxx, syy, sxy = acc[v, k]
            if n < 2:
                continue
            mx, my = sx / n, sy / n
            vx, vy = sxx / n - mx * mx, syy / n - my * my
            if vx <= 0 or vy <= 0:
                continue
            rows.append({"dt": sdt / n, "corr": (sxy / n - mx * my) / np.sqrt(vx * vy), "n": int(n)})
        out[v] = rows
    return out


def fit_curve(rows: list[dict], min_pairs: int, nugget: bool = True) -> dict:
    """Δt 구간별 상관 → η, ρ, ℓ(짝 수 가중 최소제곱, 격자 탐색). 짝이 모자라면 INDEPENDENT."""
    n = np.array([r["n"] for r in rows], float)
    if not len(rows) or n.sum() < min_pairs:
        return dict(INDEPENDENT, fallback=True, pairs=int(n.sum()))
    dt = np.array([r["dt"] for r in rows])
    c = np.clip(np.array([r["corr"] for r in rows]), -0.99, 0.999)
    base = RHO_GRID[:, None, None] + (1 - RHO_GRID[:, None, None]) * np.exp(-dt[None, None, :] / ELL_GRID[None, :, None])
    ng = NUG_GRID if nugget else NUG_GRID[:1]
    pred = (1 - ng[:, None, None, None]) * base[None]  # [η, ρ, ℓ, 구간]
    sse = (n * (pred - c) ** 2).sum(-1)
    a, b, k = np.unravel_index(np.argmin(sse), sse.shape)
    rmse = float(np.sqrt(sse[a, b, k] / n.sum()))
    return {"nugget": float(ng[a]), "rho": float(RHO_GRID[b]), "ell": float(ELL_GRID[k]), "fallback": False,
            "pairs": int(n.sum()), "rmse": round(rmse, 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FM 상관 base noise 모수 추정(평균 head 잔차)")
    ap.add_argument("--run", default="strategy_v13", help="FM mix 모델 실행 이름(평균 head를 쓴다)")
    ap.add_argument("--cases", type=int, default=5000, help="학습 분할에서 쓸 사례 수")
    ap.add_argument("--min-pairs", type=int, default=200, help="이보다 짝이 적은 변수는 독립(ρ = 0)으로 둔다")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-history", type=int, default=1024)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None, help="출력 파일(기본 outputs/<run>/fm_noise.json)")
    ap.add_argument("--cross", action="store_true", help="변수 사이 상관(s, R, ℓ_c)도 추정한다")
    ap.add_argument("--no-nugget", action="store_true", help="같은 변수 곡선을 nugget 없는 2모수로 맞춘다")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    from tqdm import tqdm

    from ventflow.features.dataset import CaseAssembler, FeatureSpace, build_target_obs, sample_cases
    from ventflow.models import collate_examples
    from ventflow.models.training import load_checkpoint
    from ventflow.train import load_inputs

    seed_everything(args.seed)
    device = select_device(args.device)
    run = PROJECT_ROOT / "outputs" / args.run
    model, extra = load_checkpoint(run / "model.pt", device)
    model.eval()
    fs = FeatureSpace.from_dict(extra["feature_space"])
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), extra.get("limit_patients"), args.seed)
    asm = CaseAssembler(fs, obs, build_target_obs(obs, fio2, vent, text), hourly, cases, stays)
    pos = sample_cases(cases, "train", args.k, np.random.default_rng(args.seed + 21))
    pos = np.sort(np.random.default_rng(args.seed + 22).choice(pos, size=min(args.cases, len(pos)), replace=False))

    per_case = []
    for s in tqdm(range(0, len(pos), args.batch_size), desc="평균 head 잔차(학습 분할)", unit="묶음"):
        exs = [asm.example(i, rng=None) for i in pos[s : s + args.batch_size]]
        b = collate_examples(exs, max_queries=None, max_history=args.max_history).to(device)
        r = model.fm_residuals(b)
        e, t, v = (r[k].float().cpu().numpy() for k in ("e", "time", "var"))
        for i in range(e.shape[0]):
            ok = np.isfinite(e[i])
            per_case.append((t[i][ok].astype(float), v[i][ok].astype(int), e[i][ok].astype(float)))

    V = len(fs.out_vars)
    table = pair_table(per_case, V)
    cross = None
    if args.cross:
        xt = cross_pair_table(per_case, V)
        cross = fit_cross(xt, V, args.min_pairs)
        s_c, l_c = cross["scale"], cross["ell"]
        print(f"변수 간 상관: s = {s_c:.3f}, ℓ_c = {l_c:.2f}h (짝 {sum(1 for k in xt):,}개 변수 쌍)")
        strong = sorted(cross["amp"].items(), key=lambda kv: -abs(kv[1]))[:10]
        for (v, w), a in strong:
            curve = ", ".join(f"{r['dt']:.1f}h: {r['corr']:.2f}" for r in xt[(v, w)])
            print(f"  {fs.out_vars[v]}–{fs.out_vars[w]}: c = {a:+.2f}  ({curve})")
        if s_c > 0:  # 같은 변수 곡선에서 변수 간 성분을 뺀다: corr_v = (1 − s)·K_v + s·exp(−Δt/ℓ_c)
            table = {v: [dict(r, corr=(r["corr"] - s_c * np.exp(-r["dt"] / l_c)) / (1 - s_c)) for r in rows]
                     for v, rows in table.items()}
    out_vars = {}
    print(f"상관 base noise 모수({args.run} 평균 head 잔차, 학습 분할 사례 {len(per_case):,}개)")
    print(f"{'변수':<14}{'짝':>9}{'η':>7}{'ρ':>7}{'ℓ(h)':>8}{'rmse':>8}  Δt별 상관(구간 평균 Δt: corr)")
    for code, name in enumerate(fs.out_vars):
        rows = table.get(code, [])
        if not rows:
            continue
        fit = fit_curve(rows, args.min_pairs, nugget=not args.no_nugget)
        out_vars[name] = dict(fit, table=[{k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}
                                          for r in rows])
        curve = ", ".join(f"{r['dt']:.1f}h: {r['corr']:.2f}" for r in rows)
        note = " (짝 부족: 독립)" if fit["fallback"] else ""
        print(f"{name:<14}{fit['pairs']:>9,}{fit['nugget']:>7.2f}{fit['rho']:>7.2f}{fit['ell']:>8.2f}{fit.get('rmse', float('nan')):>8.3f}  "
              f"{curve}{note}")
    path = Path(args.out) if args.out else run / "fm_noise.json"
    payload = {"source_run": args.run, "cases": len(per_case), "dt_edges_h": DT_EDGES.tolist(), "vars": out_vars}
    if cross is not None:
        payload["cross"] = {"vars": list(fs.out_vars), "scale": cross["scale"], "ell": cross["ell"],
                            "matrix": np.round(cross["matrix"], 6).tolist(),
                            "amp": {f"{fs.out_vars[v]}-{fs.out_vars[w]}": round(a, 4) for (v, w), a in cross["amp"].items()}}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
