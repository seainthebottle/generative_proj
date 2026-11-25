"""연구자용 검토 화면(review.html) 만들기(project_plan.md 6장).

    python -m ventflow.review.export --runs profiti_row profiti_strategy
    python -m ventflow.review.export --runs profiti_row --split val --n-cases 80 --samples 200
    python -m ventflow.review.export --runs profiti_strategy --propensity propensity   # 사례별 p(발관|H)와 positivity 표시

- 사례: 분할 안에서 환자당 하나, 발관·유지 반반(seed 고정).
- 모델·조건마다 1시간 격자(1..24h) × 출력 변수 질의를 생성해 10·50·90% 분위수, 예시 경로,
  support_state 상태 분포, 시간별 사망 확률로 요약한다.
- 결과는 자료를 내장한 단일 HTML 파일이다. 외부 라이브러리·네트워크 요청이 없다.
  환자 단위 자료가 들어 있으므로 로컬에서만 연다(2.5). 화면에는 집계만 출력한다.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT

from .forecaster import Forecaster, QueryGrid, load_forecaster

TEMPLATE = Path(__file__).with_name("template.html")
PLACEHOLDER = '"__REVIEW_DATA__"'

# 화면 표시 정보. 출력 변수가 늘면 여기에 더한다(없으면 이름 그대로 표시).
VARIABLES = [
    # key, 표시 이름, 단위, 묶음, 종류
    ("hr", "심박수", "bpm", "활력징후", "continuous"),
    ("map", "평균 동맥압", "mmHg", "활력징후", "continuous"),
    ("rr", "호흡수", "/min", "활력징후", "continuous"),
    ("spo2", "SpO₂", "%", "활력징후", "continuous"),
    ("temperature", "체온", "°C", "활력징후", "continuous"),
    ("fio2", "FiO₂", "분율", "호흡·가스교환", "continuous"),
    ("pao2", "PaO₂", "mmHg", "호흡·가스교환", "continuous"),
    ("paco2", "PaCO₂", "mmHg", "호흡·가스교환", "continuous"),
    ("ph", "pH", "", "호흡·가스교환", "continuous"),
    ("lactate", "젖산", "mmol/L", "검사", "continuous"),
    ("rass", "RASS", "", "신경", "ordinal"),
    ("gcs_motor", "GCS 운동", "", "신경", "ordinal"),
    ("support_state", "호흡 지원 상태", "", "상태", "state"),
    ("death", "사망", "", "상태", "event"),
]
SUPPORT_STATES = ["실내 공기", "저유량 산소", "HFNC", "NIV", "침습 환기"]


def _r(x: np.ndarray, nd: int) -> list:
    return [None if not np.isfinite(v) else round(float(v), nd) for v in x]


def summarize(samples: np.ndarray, variables: Sequence[str], n_paths: int) -> dict:
    """samples [n, T, V](원래 단위) → 변수별 요약. 모델이 내지 않은 변수(전부 NaN)는 뺀다."""
    kinds = {k: kind for k, *_, kind in VARIABLES}
    out = {}
    for j, v in enumerate(variables):
        s = samples[:, :, j]
        if not np.isfinite(s).any():
            continue
        s = s[np.isfinite(s).any(axis=1)]  # 정합성 필터로 비운 표본(전부 NaN인 행)은 뺀다
        kind = kinds.get(v, "continuous")
        nd = 3 if v in ("fio2", "ph", "death") else 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 사망 뒤 지운 값(NaN)만 남은 시각
            if kind == "state":
                # 그 시각에 살아 있는 표본 중 상태 분포(사망은 death 확률로 따로 보인다)
                fin = np.isfinite(s)
                st = np.where(fin, np.rint(np.nan_to_num(s)), -1).astype(int)
                alive = np.maximum(fin.sum(0), 1)
                dist = np.stack([(st == k).sum(0) / alive for k in range(len(SUPPORT_STATES))], axis=1)  # [T, K]
                dist[fin.sum(0) == 0] = np.nan
                out[v] = {"dist": [_r(row, 3) for row in dist]}
            elif kind == "event":
                out[v] = {"p": _r(np.nanmean(s, 0), 3)}
            else:
                q10, q50, q90 = np.nanquantile(s, [0.1, 0.5, 0.9], axis=0)
                out[v] = {"q10": _r(q10, nd), "q50": _r(q50, nd), "q90": _r(q90, nd),
                          "paths": [_r(p, nd) for p in s[:n_paths]]}
    return out


def postprocess_grid(samples: np.ndarray, times: np.ndarray, variables: Sequence[str]) -> np.ndarray:
    """[n, T, V] 격자 표본에 4.4 사후 제약(사망 단조·사망 뒤 값 지우기, 실내 공기 FiO₂ 0.21)을 적용."""
    from ventflow.evaluation.events import postprocess

    n, T, V = samples.shape
    names = np.repeat(np.asarray(variables), T)  # 변수별로 T개씩
    tt = np.tile(np.asarray(times, float), V)
    flat = np.transpose(samples, (0, 2, 1)).reshape(n, V * T)
    rows = np.isfinite(flat).any(axis=1)  # 정합성 필터로 비운 행은 그대로 둔다
    out = flat.copy()
    if rows.any():
        out[rows], _ = postprocess(tt, names, flat[rows], clear_after_death=True)
    return np.transpose(out.reshape(n, V, T), (0, 2, 1))


def select_cases(cases, split: str, n_cases: int, rng: np.random.Generator) -> np.ndarray:
    """분할 안에서 환자당 사례 하나, 발관·유지 반반. cases의 위치 배열(표시 순서)."""
    pos = np.flatnonzero((cases.split == split).to_numpy())
    picked = []
    for action, n in ((0, n_cases // 2), (1, n_cases - n_cases // 2)):
        cand = pos[(cases.action.to_numpy()[pos] == action)]
        cand = cand[rng.permutation(len(cand))]
        subj = cases.subject_id.to_numpy()[cand]
        _, first = np.unique(subj, return_index=True)
        one = cand[np.sort(first)]
        picked.append(one[rng.permutation(len(one))[:n]])
    allp = np.concatenate(picked)
    return allp[rng.permutation(len(allp))]


def build_payload(forecasters: Sequence[Forecaster], displays: list[dict], sample_fn, grid: QueryGrid,
                  n_samples: int, n_paths: int, meta: dict) -> dict:
    """sample_fn(forecaster, condition) → [B, n, T, V]. 실제 자료 없이도 시험할 수 있게 분리한다."""
    series, per_case = [], [dict(d, id=f"C{i + 1:03d}", forecasts={}) for i, d in enumerate(displays)]
    for f in forecasters:
        for cond in f.conditions:
            sid = f"{f.name}:{cond.key}"
            series.append({"id": sid, "model": f.name, "kind": f.kind, "condition": cond.key,
                           "condition_label": cond.label, "label": f"{f.name} · {cond.label}", "info": f.info})
            diag_store = getattr(f, "diagnostics", None)
            if diag_store is not None:
                diag_store.pop(cond.key, None)
            samp = sample_fn(f, cond)
            diags = (diag_store or {}).get(cond.key) or []
            for b, case in enumerate(per_case):
                case["forecasts"][sid] = summarize(postprocess_grid(samp[b], grid.times, grid.variables),
                                                   grid.variables, n_paths)
                if b < len(diags):
                    keep = ("discard_frac", "n_kept", "failed", "ess_frac", "low_ess")
                    # 전략 없는 모델의 discard_frac처럼 해당 없는 값(NaN)은 null로 둔다(JSON은 NaN을 못 담는다)
                    case.setdefault("diag", {})[sid] = {
                        k: ((round(float(diags[b][k]), 4) if np.isfinite(diags[b][k]) else None)
                            if isinstance(diags[b][k], float) else diags[b][k])
                        for k in keep if k in diags[b]}
    known = {k for k, *_ in VARIABLES}
    variables = [dict(zip(("key", "label", "unit", "group", "kind"), row)) for row in VARIABLES if row[0] in grid.variables]
    variables += [{"key": v, "label": v, "unit": "", "group": "기타", "kind": "continuous"}
                  for v in grid.variables if v not in known]
    return {
        "meta": {**meta, "grid_times": [float(t) for t in grid.times], "n_samples": n_samples, "n_paths": n_paths,
                 "support_states": SUPPORT_STATES, "variables": variables},
        "series": series,
        "cases": per_case,
    }


def render_html(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("</", "<\\/")  # </script>가 자료 안에 있어도 태그가 닫히지 않게
    html = TEMPLATE.read_text(encoding="utf-8")
    if PLACEHOLDER not in html:
        raise RuntimeError("template.html에 자료 자리표시자가 없습니다.")
    return html.replace(PLACEHOLDER, data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="연구자용 검토 화면(review.html)")
    ap.add_argument("--runs", nargs="+", required=True, help="outputs/ 아래 실행 이름(여러 개면 겹쳐 비교)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n-cases", type=int, default=60)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--paths", type=int, default=5, help="사례·조건마다 저장할 예시 경로 수")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--propensity", default=None, help="positivity 분류기 실행 이름. 주면 사례별 p(발관|H)를 표시")
    ap.add_argument("--positivity-min", type=float, default=0.05, help="p(발관|H)가 [x, 1-x] 밖이면 경고로 표시(제외하지 않음)")
    ap.add_argument("--out", default=None, help="기본: outputs/review/review_<split>.html")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    if args.split == "test":
        print("주의: 테스트 분할은 모든 선택이 끝난 뒤에만 본다(5.3).")

    from .context import ReviewContext

    seed_everything(args.seed)
    device = select_device(args.device)
    forecasters = [load_forecaster(PROJECT_ROOT / "outputs" / r, device) for r in args.runs]
    t1 = time.time()
    ctx = ReviewContext(Path(args.m1), Path(args.m2), args.seed)
    pos = select_cases(ctx.cases, args.split, args.n_cases, np.random.default_rng(args.seed))
    displays = [ctx.display(int(p)) for p in pos]
    if args.propensity:
        from ventflow.features.dataset import FeatureSpace
        from ventflow.guidance.classifier import load_classifier, propensity_extubation
        from ventflow.models.training import load_checkpoint

        pclf, ppay = load_classifier(PROJECT_ROOT / "outputs" / args.propensity / "classifier.pt", device)
        pbase, pextra = load_checkpoint(PROJECT_ROOT / "outputs" / ppay["base_run"] / "model.pt", device)
        asm = ctx.assembler(FeatureSpace.from_dict(pextra["feature_space"]))
        p_ext = propensity_extubation(pbase, pclf, [asm.example(int(p), rng=None) for p in pos], device)
        for d, v in zip(displays, p_ext):
            if np.isfinite(v):  # 계산 못 한 사례는 표시하지 않는다
                d["p_extubation"] = round(float(v), 4)
    n_ext = sum(d["observed"] == 0 for d in displays)
    print(f"{args.split} 사례 {len(pos)}개(발관 관찰 {n_ext}, 유지 관찰 {len(pos) - n_ext}), 적재 {time.time() - t1:.0f}s, 장치 {device}")

    grid = QueryGrid.hourly(ctx.vars)

    def sample_fn(f, cond):
        t = time.time()
        s = f.sample(ctx, pos, grid, cond, args.samples, args.seed)
        made = np.isfinite(s).any(axis=(0, 1, 2))  # 모델이 내는 변수
        bad = float(np.mean(~np.isfinite(s[..., made]))) if made.any() else float("nan")
        print(f"  {f.name} · {cond.label}: {time.time() - t:.0f}s, 변수 {int(made.sum())}개, 유한하지 않은 값 비율 {bad:.4f}")
        return s

    meta = {"split": args.split, "seed": args.seed, "runs": list(args.runs), "propensity": args.propensity,
            "positivity_min": args.positivity_min,
            "created": time.strftime("%Y-%m-%d %H:%M")}
    payload = build_payload(forecasters, displays, sample_fn, grid, args.samples, args.paths, meta)
    out = Path(args.out) if args.out else PROJECT_ROOT / "outputs" / "review" / f"review_{args.split}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload), encoding="utf-8")
    print(f"저장: {out} ({out.stat().st_size / 1e6:.1f} MB). 로컬에서만 여세요(2.5).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
