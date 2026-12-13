"""예측 모델(ForecastModel) 학습 루프와 체크포인트(project_plan.md 5.2의 1단계, 5.3, 8장).

- 손실: 실제 질의 하나당 평균 음의 로그우도.
- 검증 NLL로 early stopping과 epoch 선택(5.3).
- 체크포인트는 CPU 텐서로 저장하고 map_location으로 읽는다(8장).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from .batch import CaseExample, collate_examples
from .config import ModelConfig
from .model import ForecastModel, build_model


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 5  # 검증 NLL이 이만큼 연속으로 나아지지 않으면 멈춘다
    max_queries: int = 256  # Q (5.2)
    max_history: int | None = None
    seed: int = 7
    num_workers: int = 0
    pad_multiple: int = 64  # Q·H를 이 배수로 padding(MPS 메모리, collate_examples 참고)
    # 발관 사례(strategy 0)의 손실 가중치. 1이면 관찰 분포 그대로. 전략 조건 모델에서만 쓴다(train.py에서 막는다).
    # 학습·검증 모두 같은 가중 목적으로 epoch를 고른다. 가중하지 않은 검증 NLL과 전략별 NLL은 따로 기록한다.
    ext_weight: float = 1.0
    # 급변 점수 항의 학습 가중(ForecastModel.log_prob). 사슬 성분의 epoch 선택(pathall_weighted)에도 같은 가중을 쓴다.
    abrupt_weight: float = 1.0
    # 학습률을 epochs에 걸쳐 cosine으로 0까지 줄인다. 이때 흐름 성분(또는 성분을 나누지 않는 모델 전체)은
    # 검증 손실 최저 epoch 대신 마지막 epoch를 쓰고 early stopping 없이 epochs를 다 돈다.
    # FM 검증 손실은 일찍 평평해져 최저 epoch가 고정 학습률의 출렁임으로 정해지기 때문이다.
    # NF는 검증 NLL이 정확한 likelihood이고 후반에 과적합으로 오르므로, cosine이어도 최저 epoch를 고른다.
    lr_cosine: bool = False
    history_drop: float = 0.0
    history_min_fraction: float = 1.0
    ema_decay: float = 0.0


class _Collator:
    """epoch마다 다른 질의 부분집합을 고르되, seed로 재현 가능하게 한다. pickle 가능(macOS spawn)."""

    def __init__(self, cfg: TrainConfig, seed: int, augment_history: bool):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.history_rng = (np.random.default_rng([seed, 1]) if augment_history and
                            (cfg.history_drop > 0.0 or cfg.history_min_fraction < 1.0) else None)

    def __call__(self, examples):
        cfg = self.cfg
        return collate_examples(examples, cfg.max_queries, cfg.max_history, self.rng, cfg.pad_multiple,
                                history_rng=self.history_rng, history_drop=cfg.history_drop,
                                history_min_fraction=cfg.history_min_fraction)


def make_loader(
    examples: list[CaseExample], cfg: TrainConfig, shuffle: bool, seed: int, pin_memory: bool = False,
    *, augment_history: bool = False,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        examples,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        collate_fn=_Collator(cfg, seed, augment_history),
        num_workers=cfg.num_workers,
        generator=generator,
        pin_memory=pin_memory,
    )


def case_weights(batch, ext_weight: float) -> torch.Tensor:
    """사례별 손실 가중치 [B]. 발관(strategy 0)은 ext_weight, 나머지는 1."""
    w = torch.ones_like(batch.query_time[:, 0])
    if ext_weight != 1.0:
        w = torch.where(batch.strategy == 0, torch.full_like(w, ext_weight), w)
    return w


@torch.no_grad()
def evaluate_nll_parts(model: ForecastModel, examples: list[CaseExample], cfg: TrainConfig, device) -> dict[str, float]:
    """질의 하나당 평균 NLL: 가중(학습 목적과 같음), 가중하지 않음, 전략별. 질의 부분집합은 고정 seed."""
    from tqdm import tqdm

    model.eval()
    loader = tqdm(make_loader(examples, cfg, shuffle=False, seed=cfg.seed + 1), desc="  검증 NLL", unit="묶음",
                  leave=False)
    acc = {k: [0.0, 0.0] for k in ("weighted", "unweighted", "extubation", "maintain")}
    discrete = getattr(model.cfg, "discrete_states", False)
    if discrete:
        acc.update(path=[0.0, 0.0], flow=[0.0, 0.0], path_weighted=[0.0, 0.0], flow_weighted=[0.0, 0.0])
    abrupt = getattr(model.cfg, "abrupt_cond", False)
    treat = getattr(model.cfg, "treat_chain", False)
    if abrupt:
        acc.update(abrupt=[0.0, 0.0])
    if treat:
        acc.update(treat=[0.0, 0.0])
    if abrupt or treat:
        acc.update(pathall_weighted=[0.0, 0.0])
    for batch in loader:
        batch = batch.to(device)
        parts = model.log_prob_parts(batch)
        logp, n = parts["flow"], parts["flow_n"]
        for k in ("path", "treat", "abrupt"):
            if k in parts:
                logp, n = logp + parts[k], n + parts[f"{k}_n"]
        w = case_weights(batch, cfg.ext_weight)
        if discrete:  # 상태 사슬은 시각 하나당, 흐름은 연속 질의 하나당. *_weighted는 학습 목적과 같은 가중
            for k in ("path", "flow"):
                nk = parts[f"{k}_n"].to(w.dtype)
                acc[k][0] += -parts[k].sum().item(); acc[k][1] += nk.sum().item()
                acc[f"{k}_weighted"][0] += -(w * parts[k]).sum().item(); acc[f"{k}_weighted"][1] += (w * nk).sum().item()
        if abrupt or treat:  # 사슬 성분(상태 사슬 + 처치 사슬 + 급변 점수 예측기)의 epoch 선택 기준
            both, nb = parts["path"].clone(), parts["path_n"].to(w.dtype).clone()
            for k, wk in (("treat", 1.0), ("abrupt", cfg.abrupt_weight)):
                if k in parts:
                    nk = parts[f"{k}_n"].to(w.dtype)
                    acc[k][0] += -parts[k].sum().item(); acc[k][1] += nk.sum().item()
                    both, nb = both + wk * parts[k], nb + wk * nk
            acc["pathall_weighted"][0] += -(w * both).sum().item()
            acc["pathall_weighted"][1] += (w * nb).sum().item()
        nf = n.to(logp.dtype)
        for k, m in (("weighted", None), ("unweighted", None), ("extubation", batch.strategy == 0), ("maintain", batch.strategy == 1)):
            if k == "weighted":
                acc[k][0] += -(w * logp).sum().item(); acc[k][1] += (w * nf).sum().item()
            elif m is None:
                acc[k][0] += -logp.sum().item(); acc[k][1] += nf.sum().item()
            else:
                acc[k][0] += -logp[m].sum().item(); acc[k][1] += nf[m].sum().item()
    return {k: (t / c if c > 0 else float("nan")) for k, (t, c) in acc.items()}


def evaluate_nll(model: ForecastModel, examples: list[CaseExample], cfg: TrainConfig, device) -> float:
    """질의 하나당 평균 NLL(학습 목적과 같은 가중). ext_weight = 1이면 보통의 평균 NLL."""
    return evaluate_nll_parts(model, examples, cfg, device)["weighted"]


def fit(
    model: ForecastModel,
    train_examples: list[CaseExample] | Callable[[int], list[CaseExample]],
    val_examples: list[CaseExample],
    cfg: TrainConfig,
    device: torch.device,
    log: Callable[[str], None] = print,
    *,
    freeze_path: bool = False,
    checkpoint: str | Path | None = None,
    resume: bool = False,
) -> dict:
    """학습하고 검증 NLL이 가장 낮은 epoch의 가중치를 model에 되돌려 놓는다.

    상태 사슬과 흐름이 매개변수를 공유하지 않으면(model.separate_components) 성분별로 따로 고른다:
    사슬은 검증 상태 NLL(시각당), 흐름은 검증 연속 NLL(질의당)이 가장 낮은 epoch의 매개변수를 합친다.
    두 성분이 모두 patience epoch 동안 나아지지 않으면 멈춘다. 손실이 두 성분의 합이고 매개변수가 겹치지 않으므로
    각 성분의 기울기는 다른 성분과 무관하다(따로 학습하는 것과 같다).

    train_examples가 함수이면 epoch마다 train_examples(epoch)로 새 사례 목록을 받는다
    (2.3의 epoch별 유지 사례 표집과 dequantization 잡음을 새로 뽑기 위해).

    checkpoint를 주면 epoch마다 이어 학습에 필요한 상태(가중치, optimizer, scheduler, EMA, 선택 상태,
    history, RNG)를 그 경로에 저장한다. resume이면 그 파일에서 상태를 읽고 다음 epoch부터 잇는다.
    train_examples(epoch)는 epoch로 seed를 정하므로 이어 학습한 사례 순서는 끊기지 않은 학습과 같다.
    """
    model.to(device)
    frozen_modules = ()
    if freeze_path:
        if not model.separate_components:
            raise ValueError("상태·처치 사슬 고정에는 전용 상태 인코더가 필요합니다.")
        frozen_modules = tuple(module for name, module in model.named_children()
                               if model.component_of(name + ".") == "path")
        for module in frozen_modules:
            module.requires_grad_(False)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay)) if cfg.ema_decay else None
    selection_model = ema.module if ema is not None else model
    pin = device.type == "cuda"
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs) if cfg.lr_cosine else None

    history = {"train_nll": [], "val_nll": [], "val_nll_unweighted": [], "val_nll_extubation": [],
               "val_nll_maintain": [], "epoch_seconds": []}
    part_keys = ["unweighted", "extubation", "maintain"]
    if getattr(model.cfg, "discrete_states", False):
        part_keys += ["path", "flow"]
        history.update(val_nll_path=[], val_nll_flow=[])
    if getattr(model.cfg, "abrupt_cond", False):
        part_keys += ["abrupt"]
        history.update(val_nll_abrupt=[])
    if getattr(model.cfg, "treat_chain", False):
        part_keys += ["treat"]
        history.update(val_nll_treat=[])
    best_val, best_epoch, best_state, stale = float("inf"), -1, None, 0
    split = bool(getattr(model, "separate_components", False))
    comp = {c: {"val": float("inf"), "epoch": -1, "state": None, "stale": 0} for c in ("path", "flow")} if split else {}
    start, stopped = 0, False
    if resume:
        if checkpoint is None or not Path(checkpoint).exists():
            raise FileNotFoundError(f"이어 학습할 체크포인트가 없습니다: {checkpoint}")
        st = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if st["model_config"] != model.cfg.to_dict():
            raise ValueError("이어 학습할 체크포인트와 모델 구조 설정이 다릅니다.")
        if st["train_config"] != asdict(cfg):
            raise ValueError("이어 학습할 체크포인트와 학습 설정이 다릅니다.")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        if sched is not None:
            sched.load_state_dict(st["scheduler"])
        if ema is not None:
            ema.load_state_dict(st["ema"])
        history = st["history"]
        best_val, best_epoch, best_state, stale = st["best_val"], st["best_epoch"], st["best_state"], st["stale"]
        comp = st["comp"]
        start, stopped = st["epoch"] + 1, st["stopped"]
        torch.set_rng_state(st["rng_torch"])
        if device.type == "cuda" and st["rng_cuda"] is not None:
            torch.cuda.set_rng_state(st["rng_cuda"], device)
        log(f"이어 학습: epoch {start + 1}부터 ({checkpoint})" if not stopped else
            f"이어 학습: 체크포인트가 이미 early stopping으로 끝났습니다 ({checkpoint})")

    def save_state(epoch: int, stopped: bool) -> None:
        if checkpoint is None:
            return
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch, "stopped": stopped,
            "model_config": model.cfg.to_dict(), "train_config": asdict(cfg),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict() if sched is not None else None,
            "ema": ema.state_dict() if ema is not None else None,
            "history": history, "best_val": best_val, "best_epoch": best_epoch, "best_state": best_state,
            "stale": stale, "comp": comp,
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)  # 저장 도중 끊겨도 이전 체크포인트가 남는다

    for epoch in range(start, cfg.epochs if not stopped else start):
        t0 = time.time()
        model.train()
        for module in frozen_modules:
            module.eval()
        examples = train_examples(epoch) if callable(train_examples) else train_examples
        from tqdm import tqdm

        loader = tqdm(make_loader(examples, cfg, shuffle=True, seed=cfg.seed + 1000 * epoch, pin_memory=pin,
                                  augment_history=True),
                      desc=f"epoch {epoch + 1}/{cfg.epochs}", unit="묶음", leave=False)
        total, count = 0.0, 0
        for batch in loader:
            batch = batch.to(device)
            logp, n = model.log_prob(batch, cfg.abrupt_weight)
            w = case_weights(batch, cfg.ext_weight)
            loss = -(w * logp).sum() / (w * n).sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            if ema is not None:
                ema.update_parameters(model)
            total += -logp.sum().item()
            count += int(n.sum().item())
            loader.set_postfix(nll=f"{total / max(count, 1):.4f}", refresh=False)

        train_nll = total / max(count, 1)
        if sched is not None:
            sched.step()
        parts = evaluate_nll_parts(selection_model, val_examples, cfg, device)
        val_nll = parts["weighted"]
        history["train_nll"].append(train_nll)
        history["val_nll"].append(val_nll)
        for k in part_keys:
            history[f"val_nll_{k}"].append(parts[k])
        history["epoch_seconds"].append(time.time() - t0)
        extra = f", 상태 사슬 {parts['path']:.4f}/시각, 연속 {parts['flow']:.4f}/질의" if "path" in parts else ""
        if "treat" in parts:
            extra += f", 처치 사슬 {parts['treat']:.4f}/시각"
        if "abrupt" in parts:
            extra += f", 급변 점수 {parts['abrupt']:.4f}/사례"
        log(f"epoch {epoch + 1:3d}  train NLL {train_nll:.4f}  val NLL {val_nll:.4f}"
            f" (발관 {parts['extubation']:.4f}, 유지 {parts['maintain']:.4f}{extra}){_memory_note(device)}")

        last_flow = cfg.lr_cosine and getattr(model.cfg, "generator", "nf") == "fm"
        if split:
            sd = selection_model.state_dict()
            for c, b in comp.items():
                v = parts["pathall_weighted"] if c == "path" and "pathall_weighted" in parts else parts[f"{c}_weighted"]
                if v < b["val"] or (last_flow and c == "flow"):
                    b.update(val=v, epoch=epoch, stale=0,
                             state={k: t.detach().cpu().clone() for k, t in sd.items() if model.component_of(k) == c})
                else:
                    b["stale"] += 1
            stop = all(b["stale"] >= cfg.patience for b in comp.values())
            save_state(epoch, stop)
            if stop:
                log(f"early stopping: 상태 사슬·흐름 모두 {cfg.patience} epoch 동안 검증 NLL 개선 없음")
                break
            continue
        if val_nll < best_val or last_flow:
            best_val, best_epoch, stale = val_nll, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in selection_model.state_dict().items()}
        else:
            stale += 1
        save_state(epoch, stale >= cfg.patience)
        if stale >= cfg.patience:
            log(f"early stopping: {cfg.patience} epoch 동안 검증 NLL 개선 없음")
            break

    if split:
        merged = model.state_dict()
        for b in comp.values():
            merged.update(b["state"] or {})
        model.load_state_dict(merged)
        final = evaluate_nll_parts(model, val_examples, cfg, device)  # 합친 모델의 검증 NLL
        history.update(best_epoch=max(b["epoch"] for b in comp.values()) + 1, best_val_nll=final["weighted"],
                       best_epoch_path=comp["path"]["epoch"] + 1, best_epoch_flow=comp["flow"]["epoch"] + 1)
        for k in part_keys:
            history[f"best_val_nll_{k}"] = final[k]
        log(f"선택: 상태 사슬 epoch {comp['path']['epoch'] + 1} (상태 {final['path']:.4f}/시각), "
            f"흐름 epoch {comp['flow']['epoch'] + 1} (연속 {final['flow']:.4f}/질의)")
        return history
    if best_state is not None:
        model.load_state_dict(best_state)
    history.update(best_epoch=best_epoch + 1, best_val_nll=best_val)
    if best_epoch >= 0:
        for k in part_keys:
            history[f"best_val_nll_{k}"] = history[f"val_nll_{k}"][best_epoch]
    return history


def _memory_note(device: torch.device) -> str:
    if device.type == "mps":
        torch.mps.empty_cache()
        return f"  (MPS {torch.mps.current_allocated_memory() / 2**30:.1f} GiB, driver {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB)"
    if device.type == "cuda":
        return (f"  (CUDA max {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB,"
                f" reserved max {torch.cuda.max_memory_reserved(device) / 2**30:.1f} GiB)")
    return ""


ARCHITECTURE = "forecast_model"  # 체크포인트 표기(ForecastModel, 연속값 generator는 config의 generator)
LEGACY_ARCHITECTURES = ("profiti",)  # 예전 표기(같은 형식, 읽기만 한다)


def is_model_checkpoint(payload: dict) -> bool:
    return payload.get("architecture") in (ARCHITECTURE, *LEGACY_ARCHITECTURES)


def save_checkpoint(path: str | Path, model: ForecastModel, extra: dict | None = None) -> None:
    """가중치(CPU 텐서), 구조 설정, 부가 정보를 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": ARCHITECTURE,
        "config": model.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": copy.deepcopy(extra) if extra else {},
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[ForecastModel, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not is_model_checkpoint(payload):
        raise ValueError(f"예측 모델 체크포인트가 아닙니다: architecture = {payload.get('architecture')}")
    model = build_model(ModelConfig.from_dict(payload["config"]))
    model.load_state_dict(payload["state_dict"])
    return model.to(device), payload.get("extra", {})


def write_report(path: str | Path, history: dict, cfg: TrainConfig, device: torch.device, extra: dict | None = None) -> None:
    report = {"train_config": asdict(cfg), "device": str(device), **history, **(extra or {})}
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
