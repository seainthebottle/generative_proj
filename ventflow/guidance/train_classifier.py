"""전략 분류기 학습(project_plan.md 5.2의 2단계, 5.3, 7장 guidance 점검).

    python -m ventflow.guidance.train_classifier --base profiti_row --run guided_row            # guidance용 p(a|H,Y)
    python -m ventflow.guidance.train_classifier --base profiti_base --run propensity --propensity  # positivity용 p(a|H)

- 기반 모델(--base, 전략 조건이 없는 p(Y|H))의 이력 인코더를 고정하고, 같은 특성 공간·같은 표집 규칙
  (발관 사례 전부 + 환자별 유지 사례 최대 K개, 2.3)으로 학습한다. 기반 모델과 같은 표집 분포여야
  p(Y|H)·p_φ(a|H,Y)가 같은 분포의 Bayes 규칙이 된다.
- 격자 값은 학습 사례와 같은 dequantization 잡음을 넣은 값이다(생성값이 연속값이므로).
- 검증 log loss로 early stopping(5.3), 검증 분할에서 temperature scaling.
- 점검(7장): AUROC·log loss·Brier·ECE(보정 전후), 측정 패턴 누출(측정 여부만으로 학습한 로지스틱
  회귀의 검증 AUROC — 0.5 근처여야 한다), 분류기 확률의 분포.
- 학습 격자와 생성 격자의 차이: 학습 격자는 측정이 없는 시간에 직전 값을 반복하지만(퇴실 뒤에는 +24h까지),
  생성 격자는 매시간 새 값이라 반복이 없다. 전략별 반복 비율이 다르면 반복 구간이 측정 패턴 누출 통로가
  되므로, 전략별·변수별 반복 비율을 함께 보고한다.
--propensity: 격자 없이 이력만 보는 p(a | H). 주력 전략 조건 모델의 positivity 점검·대상 범위에 쓴다(7장).
  확률은 학습 표집 분포(환자별 유지 최대 K개)에서의 값이다.
산출: outputs/<run>/classifier.pt, report.json. 화면에는 집계만 출력한다.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.batch import CaseExample

from .classifier import ClassifierConfig, StrategyClassifier, save_classifier
from .grid import CLASSIFIER_VARS, measurement_mask, observed_grid


@dataclass
class ClfTrainConfig:
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 5
    max_history: int | None = 1024
    seed: int = 7


Item = tuple[CaseExample, np.ndarray, int]  # (사례, 격자 [T, V], 전략)


def make_items(examples: list[CaseExample], var_codes) -> list[Item]:
    return [(ex, observed_grid(ex, var_codes), int(ex.strategy)) for ex in examples]


def _batches(items: list[Item], bs: int, rng: np.random.Generator | None):
    order = rng.permutation(len(items)) if rng is not None else np.arange(len(items))
    for s in range(0, len(items), bs):
        yield [items[i] for i in order[s : s + bs]]


def _encode(base: ForecastModel, chunk: list[Item], cfg: ClfTrainConfig, device):
    batch = collate_examples([c[0] for c in chunk], max_queries=1, max_history=cfg.max_history,
                             rng=np.random.default_rng(0), pad_multiple=64).to(device)
    with torch.no_grad():
        memory, valid = base.encoder.encode_history(batch)
    grid = torch.as_tensor(np.stack([c[1] for c in chunk]), device=device)
    y = torch.as_tensor([c[2] for c in chunk], device=device, dtype=torch.float32)
    return memory, valid, grid, y


@torch.no_grad()
def predict_logits(base: ForecastModel, clf: StrategyClassifier, items: list[Item], cfg: ClfTrainConfig, device) -> np.ndarray:
    clf.eval()
    out = []
    from tqdm import tqdm

    for chunk in tqdm(_batches(items, cfg.batch_size, None), total=-(-len(items) // cfg.batch_size), desc="  예측",
                      unit="묶음", leave=False):
        memory, valid, grid, _ = _encode(base, chunk, cfg, device)
        out.append(clf(clf.context(memory, valid), grid).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def log_loss(logit: np.ndarray, y: np.ndarray) -> float:
    t = torch.as_tensor(logit, dtype=torch.float64)
    return float(F.binary_cross_entropy_with_logits(t, torch.as_tensor(y, dtype=torch.float64)))


def fit_temperature(logit: np.ndarray, y: np.ndarray) -> float:
    """검증 log loss를 최소로 하는 temperature(격자 탐색)."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 121))
    return float(grid[int(np.argmin([log_loss(logit / T, y) for T in grid]))])


def calibration_metrics(p_maint: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    from sklearn.metrics import roc_auc_score

    p = np.clip(p_maint, 1e-7, 1 - 1e-7)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = sum(abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean() for k in range(n_bins) if (bins == k).any())
    return {
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": float(ece),
    }


def fit_classifier(
    base: ForecastModel,
    clf: StrategyClassifier,
    train_items: list[Item] | Callable[[int], list[Item]],
    val_items: list[Item],
    cfg: ClfTrainConfig,
    device,
    log: Callable[[str], None] = print,
) -> dict:
    """기반 모델은 고정. 검증 log loss가 가장 낮은 epoch의 가중치로 되돌린다."""
    base.to(device).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    clf.to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    y_val = np.array([c[2] for c in val_items], dtype=float)
    hist = {"train_loss": [], "val_loss": []}
    best, best_state, best_epoch, stale = float("inf"), None, -1, 0
    for epoch in range(cfg.epochs):
        t0 = time.time()
        clf.train()
        items = train_items(epoch) if callable(train_items) else train_items
        tot, n = 0.0, 0
        from tqdm import tqdm

        bar = tqdm(_batches(items, cfg.batch_size, np.random.default_rng(cfg.seed + epoch)),
                   total=-(-len(items) // cfg.batch_size), desc=f"epoch {epoch + 1}/{cfg.epochs}", unit="묶음", leave=False)
        for chunk in bar:
            memory, valid, grid, y = _encode(base, chunk, cfg, device)
            loss = F.binary_cross_entropy_with_logits(clf(clf.context(memory, valid), grid), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(chunk)
            n += len(chunk)
        val = log_loss(predict_logits(base, clf, val_items, cfg, device), y_val)
        hist["train_loss"].append(tot / max(n, 1))
        hist["val_loss"].append(val)
        log(f"epoch {epoch + 1:3d}  train log loss {tot / max(n, 1):.4f}  val log loss {val:.4f}  ({time.time() - t0:.0f}s)")
        if val < best:
            best, best_epoch, stale = val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                log(f"early stopping: {cfg.patience} epoch 동안 검증 log loss 개선 없음")
                break
    if best_state is not None:
        clf.load_state_dict(best_state)
    hist.update(best_epoch=best_epoch + 1, best_val_loss=best)
    return hist


def leakage_check(train_items: list[Item], val_items: list[Item], var_codes) -> float:
    """측정 패턴만(시간별 측정 여부)으로 학습한 로지스틱 회귀의 검증 AUROC. 0.5 근처여야 한다(7장)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    def feats(items):
        X = np.stack([measurement_mask(c[0], var_codes).ravel() for c in items]).astype(float)
        return X, np.array([c[2] for c in items])

    Xt, yt = feats(train_items)
    Xv, yv = feats(val_items)
    if len(np.unique(yt)) < 2 or len(np.unique(yv)) < 2:
        return float("nan")
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xt, yt)
    return float(roc_auc_score(yv, lr.predict_proba(Xv)[:, 1]))


def carried_forward_frac(items: list[Item], var_codes, names) -> dict:
    """전략별·변수별로, 격자 칸 중 그 시간((h−1, h])에 실제 측정이 없어 직전 값을 반복한 비율.

    생성 격자에는 반복이 없다. 두 전략의 반복 비율이 다르면 분류기가 '평평한 구간'으로 전략을 배울 수 있다.
    """
    out = {}
    for a, label in ((0, "extubation"), (1, "maintain")):
        sub = [c for c in items if c[2] == a]
        if not sub:
            continue
        m = np.stack([measurement_mask(c[0], var_codes) for c in sub])  # [N, T, V]
        out[label] = {"cases": len(sub), **{v: round(float(1 - m[:, :, j].mean()), 4) for j, v in enumerate(names)}}
    return out


def main(argv=None) -> int:
    from ventflow.features.dataset import CaseAssembler, FeatureSpace, build_target_obs, sample_cases
    from ventflow.models.training import load_checkpoint
    from ventflow.train import load_inputs

    ap = argparse.ArgumentParser(description="전략 분류기 p_φ(a | H, Y) 학습")
    ap.add_argument("--base", required=True, help="기반 p(Y|H) 실행 이름(outputs/<base>/model.pt)")
    ap.add_argument("--run", required=True, help="결과 폴더 이름(outputs/<run>/classifier.pt)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--propensity", action="store_true", help="격자 없이 이력만 보는 positivity 분류기 p(a|H)")
    ap.add_argument("--k", type=int, default=4, help="환자별 유지 사례 표집 수. 기반 모델과 같게 둔다(2.3)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-history", type=int, default=1024)
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    device = select_device(args.device)
    base, extra = load_checkpoint(PROJECT_ROOT / "outputs" / args.base / "model.pt", device)
    if base.cfg.n_strategies:
        ap.error(f"--base {args.base}는 전략 조건 모델이다. guidance의 기반은 p(Y|H) 모델이어야 한다(5.2).")
    fs = FeatureSpace.from_dict(extra["feature_space"])
    out = PROJECT_ROOT / "outputs" / args.run
    print(f"장치: {device}, 기반 모델: {args.base}")

    t = time.time()
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), extra.get("limit_patients"), args.seed)
    asm = CaseAssembler(fs, obs, build_target_obs(obs, fio2, vent, text), hourly, cases, stays)
    variables = () if args.propensity else CLASSIFIER_VARS
    var_codes = [fs.out_codes[v] for v in variables]
    val_pos = sample_cases(cases, "val", args.k, np.random.default_rng(args.seed + 1))
    val_rng = np.random.default_rng(args.seed + 2)
    from tqdm import tqdm

    val_items = make_items([asm.example(i, val_rng) for i in tqdm(val_pos, desc="검증 사례 조립", unit="사례")], var_codes)
    print(f"입력 준비 {time.time() - t:.0f}s, 검증 사례 {len(val_items):,}")

    first_train: list[Item] = []

    def train_items(epoch: int) -> list[Item]:
        pos = sample_cases(cases, "train", args.k, np.random.default_rng(args.seed + 100 + epoch))
        rng = np.random.default_rng(args.seed + 10_000 + epoch)
        items = make_items([asm.example(i, rng) for i in tqdm(pos, desc=f"epoch {epoch + 1} 사례 조립", unit="사례",
                                                               leave=False)], var_codes)
        if epoch == 0:
            first_train.extend(items)
        return items

    cfg = ClfTrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                         max_history=args.max_history, seed=args.seed)
    clf = StrategyClassifier(ClassifierConfig(d_model=base.cfg.d_model, n_grid_vars=len(var_codes), hidden=args.hidden))
    hist = fit_classifier(base, clf, train_items, val_items, cfg, device)

    y_val = np.array([c[2] for c in val_items], dtype=float)
    logit = predict_logits(base, clf, val_items, cfg, device)
    before = calibration_metrics(1 / (1 + np.exp(-logit)), y_val)
    T = fit_temperature(logit, y_val)
    clf.temperature.fill_(T)
    p = 1 / (1 + np.exp(-logit / T))
    after = calibration_metrics(p, y_val)
    # 측정 패턴 점검은 격자를 쓰는 분류기에만 의미가 있다
    leak = None if args.propensity else leakage_check(first_train, val_items, var_codes)
    carried = None if args.propensity else carried_forward_frac(val_items, var_codes, variables)
    p_ext = 1 - p
    report = {
        "kind": "propensity p(a|H)" if args.propensity else "guidance p(a|H,Y)",
        **hist,
        "train_config": asdict(cfg),
        "base_run": args.base,
        "variables": list(variables),
        "temperature": T,
        "val_metrics_before_temperature": before,
        "val_metrics": after,
        "measurement_pattern_auroc": leak,
        "val_carried_forward_frac": carried,
        "val_p_extubation_quantiles": {q: float(np.quantile(p_ext, q / 100)) for q in (1, 5, 25, 50, 75, 95, 99)},
        "val_extreme_frac": {"p_ext<0.01": float((p_ext < 0.01).mean()), "p_ext>0.99": float((p_ext > 0.99).mean())},
        "val_positivity_frac": {f"p_ext<{c}": {"extubation": float((p_ext[y_val == 0] < c).mean()) if (y_val == 0).any() else None,
                                              "maintain": float((p_ext[y_val == 1] < c).mean()) if (y_val == 1).any() else None}
                                for c in (0.01, 0.02, 0.05, 0.1)},
        "val_cases": len(val_items),
        "val_extubation": int((y_val == 0).sum()),
        "device": str(device),
    }
    save_classifier(out / "classifier.pt", clf, args.base, list(variables), report)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    show = {k: report[k] for k in ("best_epoch", "best_val_loss", "temperature", "measurement_pattern_auroc")}
    print(json.dumps({**show, "val_metrics": after, "before_temperature": before}, ensure_ascii=False, indent=1))
    if args.propensity:
        print("관찰된 전략별로 p(발관|H)가 기준보다 작은 검증 사례 비율(대상 범위 결정용):")
        print(json.dumps(report["val_positivity_frac"], ensure_ascii=False))
    else:
        print("검증 격자 칸 중 직전 값을 반복한 비율(측정 없는 시간). 두 전략이 비슷해야 한다:")
        print(json.dumps(report["val_carried_forward_frac"], ensure_ascii=False))
    print(f"저장: {out / 'classifier.pt'}, {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
