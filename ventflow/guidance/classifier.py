"""전략 분류기 p_φ(a | H, Y) (project_plan.md 5.2의 2단계).

- 이력 context는 기반 모델(p(Y|H))의 이력 인코더 출력(memory)을 고정해서 그대로 쓴다. 분류기는 그 위의
  attention pooling과, 1시간 격자 값(grid.py)을 받는 작은 MLP만 학습한다.
- 출력 logit은 log p(유지) − log p(발관). temperature로 나눈 값을 돌려준다(검증 분할에서 맞춘다, 5.3).
- context는 Y와 무관하므로 사례마다 한 번 계산하고, 제안 표본마다 격자만 바꿔 넣는다.
- n_grid_vars = 0이면 이력만 보는 positivity 분류기 p(a | H)다(7장 전략 조건 점검, 대상 범위).
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ClassifierConfig:
    d_model: int
    n_grid_vars: int = 4
    n_hours: int = 24
    hidden: int = 128
    dropout: float = 0.1


class StrategyClassifier(nn.Module):
    def __init__(self, cfg: ClassifierConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.pool_q = nn.Parameter(torch.randn(d) * 0.02)
        self.pool_k = nn.Linear(d, d)
        self.grid = (
            nn.Sequential(nn.Linear(cfg.n_hours * cfg.n_grid_vars, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout))
            if cfg.n_grid_vars > 0 else None
        )
        self.head = nn.Sequential(
            nn.Linear(d + (cfg.hidden if self.grid is not None else 0), cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, 1)
        )
        self.register_buffer("temperature", torch.ones(()))

    def context(self, memory: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """이력 memory [B, L, d] → context [B, d] (유효 토큰에 대한 attention pooling)."""
        score = (self.pool_k(memory) @ self.pool_q) / math.sqrt(self.cfg.d_model)
        score = score.masked_fill(~valid, float("-inf"))
        attn = torch.softmax(score, dim=-1)
        return (attn.unsqueeze(-1) * memory).sum(1)

    @property
    def uses_grid(self) -> bool:
        return self.grid is not None

    def forward(self, ctx: torch.Tensor, grid: torch.Tensor | None = None) -> torch.Tensor:
        """ctx [N, d], grid [N, T, V] → logit [N] = (log p(유지) − log p(발관)) / temperature. 격자 없는 분류기는 grid를 무시."""
        z = ctx if self.grid is None else torch.cat([ctx, self.grid(grid.flatten(1))], dim=-1)
        return self.head(z).squeeze(-1) / self.temperature

    @staticmethod
    def log_prob(logit: torch.Tensor, strategy: torch.Tensor) -> torch.Tensor:
        """log p_φ(a | H, Y). strategy 0 = 발관, 1 = 유지."""
        return torch.where(strategy == 1, F.logsigmoid(logit), F.logsigmoid(-logit))


def save_classifier(path: str | Path, clf: StrategyClassifier, base_run: str, variables: list[str], extra: dict) -> None:
    payload = {
        "architecture": "strategy_classifier",
        "base_run": base_run,
        "variables": list(variables),
        "config": asdict(clf.cfg),
        "state_dict": {k: v.detach().cpu() for k, v in clf.state_dict().items()},
        "extra": copy.deepcopy(extra),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_classifier(path: str | Path, device: torch.device | str = "cpu") -> tuple[StrategyClassifier, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("architecture") != "strategy_classifier":
        raise ValueError(f"전략 분류기 체크포인트가 아닙니다: {payload.get('architecture')}")
    clf = StrategyClassifier(ClassifierConfig(**payload["config"]))
    clf.load_state_dict(payload["state_dict"])
    return clf.to(device).eval(), payload


@torch.no_grad()
def propensity_extubation(base, clf: StrategyClassifier, examples, device, batch_size: int = 64,
                          max_history: int | None = 1024) -> "np.ndarray":
    """positivity 분류기로 사례별 p(발관 | H). base는 분류기를 학습할 때 고정한 p(Y|H) 모델."""
    import numpy as np

    from ventflow.models import collate_examples

    if clf.uses_grid:
        raise ValueError("격자를 쓰는 분류기 p(a|H,Y)다. positivity에는 --propensity로 학습한 p(a|H)를 쓴다.")
    base.eval()
    clf.eval()
    out = []
    for s in range(0, len(examples), batch_size):
        batch = collate_examples(examples[s : s + batch_size], max_queries=1, max_history=max_history,
                                 rng=np.random.default_rng(0), pad_multiple=64).to(device)
        logit = clf(clf.context(*base.encoder.encode_history(batch)))
        out.append(torch.sigmoid(-logit).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)
