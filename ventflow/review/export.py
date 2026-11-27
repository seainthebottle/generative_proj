"""연구자용 검토 화면(review.html) 만들기(project_plan.md 6장).

    python -m ventflow.review.export --runs profiti_row profiti_strategy
    python -m ventflow.review.export --runs profiti_row --split val --n-cases 80 --samples 200
    python -m ventflow.review.export --runs profiti_strategy --propensity propensity   # 사례별 p(발관|H)와 positivity 표시
    python -m ventflow.review.export --runs strategy_v2 strategy_v4 --subjects 10001234 10005678   # 지정한 환자

- 사례: 분할 안에서 환자당 하나, 발관·유지 반반(seed 고정). --subjects를 주면 그 환자들의 사례(발관 사례 전부 +
  유지 사례 seed로 하나, 환자당 최대 --max-per-subject개)를 분할과 무관하게 쓴다. 화면에는 subject_id 대신
  지정한 순서의 번호(P1, P2, …)만 넣는다. 학습 분할 환자는 모델이 본 자료이므로 화면에 표시한다.
- 사례·조건마다 24시간 event 확률(사망, 재삽관, 구조 환기, 호흡부전; 격자 채점과 같은 판정, ABG 기준은
  --abg-every 간격)과 그 사례의 실제 결과(관찰된 전략에서)를 함께 넣는다.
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


def select_subjects(cases, subjects: Sequence[int], max_per: int, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    """지정한 환자들의 사례 위치와 화면 이름(P{환자 순서}-{사례 번호}). 발관 사례 전부 + 유지 사례 하나, 환자당 최대 max_per개."""
    pos, names = [], []
    subj = cases.subject_id.to_numpy()
    act = cases.action.to_numpy()
    for j, s in enumerate(subjects, start=1):
        mine = np.flatnonzero(subj == s)
        if not len(mine):
            continue
        ext = mine[act[mine] == 0]
        mnt = mine[act[mine] == 1]
        pick = list(ext) + ([int(rng.choice(mnt))] if len(mnt) else [])
        for k, p in enumerate(pick[:max_per], start=1):
            pos.append(int(p))
            names.append(f"P{j}-{k}")
    return np.asarray(pos, dtype=int), names


def select_balanced_clinical_cases(cases, hourly_ss, split: str, n_cases: int, rng: np.random.Generator) -> np.ndarray:
    """재삽관/구조환기 발생 발관 사례, 평탄 발관 사례, 유지 사례를 고르게 뽑아 임상 비교가 한눈에 되게 한다."""
    pos = np.flatnonzero((cases.split == split).to_numpy())
    act = cases.action.to_numpy()
    subj = cases.subject_id.to_numpy()

    def _one_per_pt(cands):
        if not len(cands):
            return cands
        cands = cands[rng.permutation(len(cands))]
        _, first = np.unique(subj[cands], return_index=True)
        return cands[np.sort(first)]

    ext_all = _one_per_pt(pos[act[pos] == 0])
    mnt_all = _one_per_pt(pos[act[pos] == 1])
    # 2..24h 중 재삽관(4) 또는 NIV(3) 발생 발관 사례 우선 확보
    late_ss = hourly_ss[ext_all, 2:25]
    is_fail = ((late_ss == 4) | (late_ss == 3)).any(axis=1)
    ext_fail = ext_all[is_fail]
    ext_ok = ext_all[~is_fail]

    n_ext_target = max(1, int(round(n_cases * 0.7)))  # 발관 사례 70%, 유지 30%
    pick_fail = ext_fail[: min(len(ext_fail), max(10, n_ext_target // 2))]
    rem_ext = n_ext_target - len(pick_fail)
    pick_ok = ext_ok[: min(len(ext_ok), max(0, rem_ext))]
    pick_mnt = mnt_all[: min(len(mnt_all), max(0, n_cases - len(pick_fail) - len(pick_ok)))]
    merged = np.concatenate([pick_fail, pick_ok, pick_mnt])
    return merged[rng.permutation(len(merged))]


def select_cases(cases, split: str, n_cases: int, rng: np.random.Generator, only: int | None = None) -> np.ndarray:
    """분할 안에서 환자당 사례 하나, 발관·유지 반반(only를 주면 그 전략 관찰만). cases의 위치 배열(표시 순서)."""
    pos = np.flatnonzero((cases.split == split).to_numpy())
    picked = []
    plan = ((only, n_cases),) if only is not None else ((0, n_cases // 2), (1, n_cases - n_cases // 2))
    for action, n in plan:
        cand = pos[(cases.action.to_numpy()[pos] == action)]
        cand = cand[rng.permutation(len(cand))]
        subj = cases.subject_id.to_numpy()[cand]
        _, first = np.unique(subj, return_index=True)
        one = cand[np.sort(first)]
        picked.append(one[rng.permutation(len(one))[:n]])
    allp = np.concatenate(picked)
    return allp[rng.permutation(len(allp))]


REVIEW_EVENTS = ("death", "reintubation", "rescue_ventilation", "respiratory_failure")


def _num(x, nd: int):
    return round(float(x), nd) if x is not None and np.isfinite(x) else None


def actual_abrupt(ref, pre: np.ndarray, feat: np.ndarray, action: int) -> dict:
    """실제 경과의 급변 지수: A(유지 사례 기준 표준화 크기), 같은 전략 학습 사례 중 백분위, 정규 점수 s,
    유지 95백분위 초과 여부, 변수별 이전·이후 평균과 SD 비."""
    from ventflow.features import abrupt as AB

    A = float(ref.magnitude(feat[None])[0])
    q = ref.score_q.get(int(action))
    pct = float(AB._pct(np.array([A]), q)[0]) if q is not None else np.nan
    mnt = ref.score_q.get(1)
    p95 = float(np.interp(95.0, AB._P, mnt)) if mnt is not None else np.nan
    V = len(ref.vars)
    per = {}
    for j, v in enumerate(ref.vars):
        dmu, lsr = feat[j], feat[V + j]
        if np.isfinite(dmu) or np.isfinite(lsr):
            per[v] = {"pre": _num(pre[j, 0], 1), "post": _num(pre[j, 0] + dmu, 1), "dmu": _num(dmu, 1),
                      "sd_ratio": _num(np.exp(lsr), 2) if np.isfinite(lsr) else None}
    return {"hours": int(ref.hours), "A": _num(A, 2), "pct": _num(pct, 0), "s": _num(float(ref.score(feat[None], int(action))[0]), 2),
            "mnt_p95": _num(p95, 2), "over_mnt_p95": bool(np.isfinite(A) and np.isfinite(p95) and A > p95),
            "vars": per}


def generated_abrupt(ref, pre: np.ndarray, pp: np.ndarray, variables: Sequence[str], strategy: int) -> dict:
    """사후 처리한 격자 표본 [n, T, V]의 급변 지수(실제와 같은 함수, 이전 구간은 실제 이력)."""
    from ventflow.features import abrupt as AB

    grid = {v: pp[:, :, list(variables).index(v)] for v in ref.vars if v in variables}
    if not grid:
        return {}
    F = AB.features_grid(pre, grid, ref.hours, ref.vars)
    s, A = ref.score(F, strategy), ref.magnitude(F)
    s, A = s[np.isfinite(s)], A[np.isfinite(A)]
    if not len(s):
        return {}
    return {"s_mean": _num(s.mean(), 2), "s_sd": _num(s.std(), 2), "A_med": _num(np.median(A), 2),
            "A_q90": _num(np.quantile(A, 0.9), 2)}


def _flat(samples: np.ndarray, times: np.ndarray, variables: Sequence[str]):
    n, T, V = samples.shape
    names = np.repeat(np.asarray(variables), T)
    tt = np.tile(np.asarray(times, float), V)
    return tt, names, np.transpose(samples, (0, 2, 1)).reshape(n, V * T)


def grid_events(samples: np.ndarray, times: np.ndarray, variables: Sequence[str], strategy: int,
                abg_every: float | None) -> dict:
    """사후 처리한 격자 표본 [n, T, V](원래 단위) → event별 24시간 발생 확률(정의되지 않으면 None)."""
    from ventflow.evaluation.events import HOURS, abg_schedule, detect_events

    tt, names, flat = _flat(samples, times, variables)
    flat = flat[np.isfinite(flat).any(axis=1)]
    if not len(flat):
        return {}
    ev = detect_events(tt, names, flat, strategy, abg_schedule(abg_every) if abg_every else None)
    out = {}
    for e in REVIEW_EVENTS:
        g = ev[e]
        out[e] = None if np.isnan(g).all() else round(float(np.mean(g <= HOURS)), 3)
    return out


def observed_events(d: dict, variables: Sequence[str], events: Sequence[str] = REVIEW_EVENTS) -> dict:
    """사례의 실제 관측(표시 자료)으로 같은 판정. 1 발생, 0 없음, None 모름(24시간 전 추적 종료) 또는 해당 없음."""
    from ventflow.evaluation.events import detect_events, follow_up_hours, observed_outcome, postprocess

    t, n, v = [], [], []
    for var, (ts, vs) in d["actual"].items():
        if var in ("support_state", "death"):
            continue
        t += list(ts); n += [var] * len(ts); v += list(vs)
    for var, arr in (("support_state", d["actual_support"]), ("death", d["actual_death"])):
        for h in range(1, len(arr)):
            if arr[h] is not None:
                t.append(float(h)); n.append(var); v.append(float(arr[h]))
    t, n = np.asarray(t, float), np.asarray(n)
    pp, _ = postprocess(t, n, np.asarray(v, float)[None, :], clear_after_death=True)
    ev = detect_events(t, n, pp, d["observed"])
    follow = follow_up_hours(t, n)
    out = {}
    for e in events:
        o = observed_outcome(float(ev[e][0]), follow[e])
        out[e] = None if np.isnan(o) else int(o)
    return out


def build_payload(forecasters: Sequence[Forecaster], displays: list[dict], sample_fn, grid: QueryGrid,
                  n_samples: int, n_paths: int, meta: dict, abg_every: float | None = 6.0,
                  abrupt_pre: list | None = None) -> dict:
    """sample_fn(forecaster, condition) → [B, n, T, V]. 실제 자료 없이도 시험할 수 있게 분리한다.
    abrupt_pre: 사례별 t₀ 직전 구간 통계 [V, 2]. 주면 급변 기준이 있는 모델의 생성 경로 급변 지수를 넣는다."""
    series, per_case = [], [dict(d, id=d.get("id") or f"C{i + 1:03d}", forecasts={}, events={})
                            for i, d in enumerate(displays)]
    for case in per_case:
        case["observed_events"] = observed_events(case, grid.variables)
    from tqdm import tqdm

    jobs = [(f, cond) for f in forecasters for cond in f.conditions]
    for f, cond in tqdm(jobs, desc="모델·조건별 생성", unit="계열"):
        sid = f"{f.name}:{cond.key}"
        series.append({"id": sid, "model": f.name, "kind": f.kind, "condition": cond.key,
                       "condition_label": cond.label, "label": f"{f.name} · {cond.label}", "info": f.info})
        diag_store = getattr(f, "diagnostics", None)
        if diag_store is not None:
            diag_store.pop(cond.key, None)
        samp = sample_fn(f, cond)
        diags = (diag_store or {}).get(cond.key) or []
        for b, case in enumerate(per_case):
            pp = postprocess_grid(samp[b], grid.times, grid.variables)
            case["forecasts"][sid] = summarize(pp, grid.variables, n_paths)
            strat = cond.strategy if cond.strategy is not None else case["observed"]
            case["events"][sid] = grid_events(pp, grid.times, grid.variables, strat, abg_every)
            ref = getattr(f, "abrupt_ref", None)
            if ref is not None and abrupt_pre is not None:
                case.setdefault("abrupt_gen", {})[sid] = generated_abrupt(ref, abrupt_pre[b], pp, grid.variables, strat)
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
                 "support_states": SUPPORT_STATES, "variables": variables, "events": list(REVIEW_EVENTS)},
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
    ap.add_argument("--subjects", type=int, nargs="+", default=None,
                    help="지정한 환자(subject_id)의 사례만. 분할과 무관. 화면에는 P1, P2, …로만 표시")
    ap.add_argument("--max-per-subject", type=int, default=3, help="--subjects에서 환자당 최대 사례 수")
    ap.add_argument("--abg-every", type=float, default=6.0, help="event 확률의 ABG 기준 판정 간격(h). 0이면 매시간")
    ap.add_argument("--only", default="all", choices=["all", "extubation", "maintain"],
                    help="이 전략을 관찰한 사례만(--n-cases개 모두). --subjects와 함께 쓰지 않는다")
    ap.add_argument("--balanced-events", action="store_true",
                    help="재삽관·구조환기 발생 발관 사례와 성공 발관 사례, 유지 사례를 고르게 포함해 비교하기 좋게 구성")
    ap.add_argument("--sort-abrupt", action="store_true", help="실제 급변 지수가 큰 사례부터 표시(급변 기준이 있는 모델이 필요)")
    ap.add_argument("--out", default=None, help="기본: outputs/review/review_<split>.html (--subjects면 review_subjects.html)")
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
    rng = np.random.default_rng(args.seed)
    if args.subjects:
        pos, labels = select_subjects(ctx.cases, args.subjects, args.max_per_subject, rng)
        found = len({lab.split("-")[0] for lab in labels})
        print(f"지정 환자 {len(args.subjects)}명 중 {found}명의 사례 {len(pos)}개")
        if not len(pos):
            raise SystemExit("지정한 환자의 사례가 없습니다.")
        split_of = ctx.cases.split.to_numpy()[pos]
        displays = [dict(ctx.display(int(p)), id=lab, split=str(sp)) for p, lab, sp in zip(pos, labels, split_of)]
        n_train = int((split_of == "train").sum())
        if n_train:
            print(f"  주의: {n_train}개 사례가 학습 분할입니다(모델이 학습에 본 환자). 화면에 표시됩니다.")
    else:
        only = {"all": None, "extubation": 0, "maintain": 1}[args.only]
        if args.balanced_events and only is None:
            pos = select_balanced_clinical_cases(ctx.cases, ctx.hourly_ss, args.split, args.n_cases, rng)
        else:
            pos = select_cases(ctx.cases, args.split, args.n_cases, rng, only)
        from tqdm import tqdm

        displays = [dict(ctx.display(int(p)), split=args.split) for p in tqdm(pos, desc="사례 표시 자료", unit="사례")]
    # 급변 지수: 급변 기준이 있는 첫 모델의 기준으로 실제 경과를 재고, 급변 조건 모델은 이력만으로 낸 예측도 넣는다
    abrupt_pre = None
    ab = next((f for f in forecasters if getattr(f, "abrupt_ref", None) is not None), None)
    if ab is not None:
        ref, asm = ab.abrupt_ref, ctx.assembler(ab.fs)
        parts = [asm.abrupt_parts(int(p), ref.hours, ref.vars) for p in pos]
        for d, (pre, feat) in zip(displays, parts):
            d["abrupt"] = actual_abrupt(ref, pre, feat, int(d["observed"]))
        order = np.arange(len(pos))
        if args.sort_abrupt:  # 실제 급변 지수가 큰 사례부터(잴 수 없는 사례는 끝)
            A = np.array([d["abrupt"]["A"] if d["abrupt"]["A"] is not None else -np.inf for d in displays])
            order = np.argsort(-A, kind="stable")
        pos = pos[order]
        displays = [displays[k] for k in order]
        abrupt_pre = [parts[k][0] for k in order]
        for f in forecasters:
            if not hasattr(f, "abrupt_prediction"):
                continue
            fasm = ctx.assembler(f.fs)
            if fasm.abrupt_clf is not None:
                fasm.prewarm_clf(pos)
            exs = [fasm.example(int(p), rng=None) for p in pos]
            for key, strat in (("extubation", 0), ("maintain", 1)):
                pred = f.abrupt_prediction(exs, strat, ctx=ctx, positions=pos)
                if pred is None:
                    break
                clf_extra = None
                if fasm.abrupt_clf is not None:
                    from ventflow.guidance.abrupt_classifier import extract_matrix

                    X_c = extract_matrix(fasm, pos, strategies=np.full(len(pos), strat, dtype=int),
                                         include_context=fasm.abrupt_clf.include_context)
                    clf_extra = fasm.abrupt_clf.predict_from_matrix(X_c)
                for idx_d, (d, (mu, sd)) in enumerate(zip(displays, pred)):
                    entry = {"mu": _num(mu, 2), "sd": _num(sd, 2)}
                    if clf_extra is not None:
                        entry["p_top20"] = _num(clf_extra["p_top20"][idx_d], 3)
                        entry["p_reintub"] = _num(clf_extra["p_reintub"][idx_d], 3) if strat == 0 else None
                        entry["p_rescue"] = _num(clf_extra["p_rescue"][idx_d], 3) if strat == 0 else None
                    d.setdefault("abrupt_pred", {}).setdefault(f.name, {})[key] = entry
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

    meta = {"split": "지정 환자" if args.subjects else args.split, "seed": args.seed, "runs": list(args.runs),
            "propensity": args.propensity, "abg_every": args.abg_every,
            "positivity_min": args.positivity_min,
            "created": time.strftime("%Y-%m-%d %H:%M")}
    payload = build_payload(forecasters, displays, sample_fn, grid, args.samples, args.paths, meta,
                            abg_every=args.abg_every or None, abrupt_pre=abrupt_pre)
    default = "review_subjects.html" if args.subjects else f"review_{args.split}.html"
    out = Path(args.out) if args.out else PROJECT_ROOT / "outputs" / "review" / default
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload), encoding="utf-8")
    print(f"저장: {out} ({out.stat().st_size / 1e6:.1f} MB). 로컬에서만 여세요(2.5).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
