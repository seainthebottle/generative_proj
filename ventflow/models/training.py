"""ProFITi 학습 루프와 체크포인트(project_plan.md 5.2의 1단계, 5.3, 8장).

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
from torch.utils.data import DataLoader

from .batch import CaseExample, collate_examples
from .encoder import ProFITiConfig
from .profiti import ProFITi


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


class _Collator:
    """epoch마다 다른 질의 부분집합을 고르되, seed로 재현 가능하게 한다. pickle 가능(macOS spawn)."""

    def __init__(self, max_queries, max_history, seed, pad_multiple=1):
        self.max_queries = max_queries
        self.max_history = max_history
        self.pad_multiple = pad_multiple
        self.rng = np.random.default_rng(seed)

    def __call__(self, examples):
        return collate_examples(examples, self.max_queries, self.max_history, self.rng, self.pad_multiple)


def make_loader(
    examples: list[CaseExample], cfg: TrainConfig, shuffle: bool, seed: int, pin_memory: bool = False
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        examples,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        collate_fn=_Collator(cfg.max_queries, cfg.max_history, seed, cfg.pad_multiple),
        num_workers=cfg.num_workers,
        generator=generator,
        pin_memory=pin_memory,
    )


@torch.no_grad()
def evaluate_nll(model: ProFITi, examples: list[CaseExample], cfg: TrainConfig, device) -> float:
    """질의 하나당 평균 NLL. 질의 부분집합은 고정 seed로 골라 epoch 간 비교가 가능하다."""
    model.eval()
    loader = make_loader(examples, cfg, shuffle=False, seed=cfg.seed + 1)
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        logp, n = model.log_prob(batch)
        total += -logp.sum().item()
        count += int(n.sum().item())
    return total / max(count, 1)


def fit(
    model: ProFITi,
    train_examples: list[CaseExample] | Callable[[int], list[CaseExample]],
    val_examples: list[CaseExample],
    cfg: TrainConfig,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> dict:
    """학습하고 검증 NLL이 가장 낮은 epoch의 가중치를 model에 되돌려 놓는다.

    train_examples가 함수이면 epoch마다 train_examples(epoch)로 새 사례 목록을 받는다
    (2.3의 epoch별 유지 사례 표집과 dequantization 잡음을 새로 뽑기 위해).
    """
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pin = device.type == "cuda"

    history = {"train_nll": [], "val_nll": [], "epoch_seconds": []}
    best_val, best_epoch, best_state, stale = float("inf"), -1, None, 0

    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        examples = train_examples(epoch) if callable(train_examples) else train_examples
        loader = make_loader(examples, cfg, shuffle=True, seed=cfg.seed + 1000 * epoch, pin_memory=pin)
        total, count = 0.0, 0
        for batch in loader:
            batch = batch.to(device)
            logp, n = model.log_prob(batch)
            loss = -logp.sum() / n.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += -logp.sum().item()
            count += int(n.sum().item())

        train_nll = total / max(count, 1)
        val_nll = evaluate_nll(model, val_examples, cfg, device)
        history["train_nll"].append(train_nll)
        history["val_nll"].append(val_nll)
        history["epoch_seconds"].append(time.time() - t0)
        log(f"epoch {epoch + 1:3d}  train NLL {train_nll:.4f}  val NLL {val_nll:.4f}{_memory_note(device)}")

        if val_nll < best_val:
            best_val, best_epoch, stale = val_nll, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                log(f"early stopping: {cfg.patience} epoch 동안 검증 NLL 개선 없음")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history.update(best_epoch=best_epoch + 1, best_val_nll=best_val)
    return history


def _memory_note(device: torch.device) -> str:
    if device.type == "mps":
        torch.mps.empty_cache()
        return f"  (MPS {torch.mps.current_allocated_memory() / 2**30:.1f} GiB, driver {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB)"
    if device.type == "cuda":
        return f"  (CUDA max {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB)"
    return ""


def save_checkpoint(path: str | Path, model: ProFITi, extra: dict | None = None) -> None:
    """가중치(CPU 텐서), 구조 설정, 부가 정보를 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": "profiti",
        "config": model.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": copy.deepcopy(extra) if extra else {},
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[ProFITi, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("architecture") != "profiti":
        raise ValueError(f"ProFITi 체크포인트가 아닙니다: {payload.get('architecture')}")
    model = ProFITi(ProFITiConfig.from_dict(payload["config"]))
    model.load_state_dict(payload["state_dict"])
    return model.to(device), payload.get("extra", {})


def write_report(path: str | Path, history: dict, cfg: TrainConfig, device: torch.device, extra: dict | None = None) -> None:
    report = {"train_config": asdict(cfg), "device": str(device), **history, **(extra or {})}
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
