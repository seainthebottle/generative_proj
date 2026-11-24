"""장치 선택과 seed 고정 (project_plan.md 8장)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def select_device(preference: str = "auto") -> torch.device:
    """`auto`이면 CUDA → MPS → CPU 순서로 쓸 수 있는 장치를 고른다."""
    preference = preference.lower()
    if preference not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"알 수 없는 장치: {preference}")
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 쓸 수 없습니다.")
    if preference == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS를 쓸 수 없습니다.")
    return torch.device(preference)


def seed_everything(seed: int) -> None:
    """Python·NumPy·PyTorch(장치별 포함)의 seed를 고정한다."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU, CUDA, MPS 모두에 적용된다
