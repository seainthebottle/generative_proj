"""전략별 생성: importance resampling + 정합성 필터(project_plan.md 5.2의 2단계, 7장).

목표 분포 p(Y | H, a) ∝ p(Y | H) · p_φ(a | H, Y)^w (w = 1이 Bayes 규칙, 평가 기본값).
1. 기반 모델 p(Y | H)에서 제안 표본 M개를 뽑는다(사례 질의 + 분류기 격자 + 첫 1시간 support_state).
2. 정합성 필터: 첫 1시간 support_state가 전략과 모순되면(a = 0인데 침습 환기 4, a = 1인데 4가 아님) 버린다.
3. 남은 표본의 가중치 p_φ(a | H, Y)^w로 N개를 복원 재표집한다.

사례별 진단:
- p_hat: p(a | H) 추정 = 제안 표본에 대한 p_φ(a | H, Y)의 평균(필터 전). positivity 확인용.
- discard: 필터로 버린 제안 표본 비율. 높으면 guidance가 약하다는 신호.
- ess: 재표집 가중치의 유효 표본 수. M의 10% 미만이면 신뢰 낮음.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ventflow.models import ProFITi, collate_examples
from ventflow.models.batch import CaseExample

from .classifier import StrategyClassifier
from .grid import GRID_HOURS, ensure_queries, grid_pairs


@dataclass
class GuidanceConfig:
    n_proposals: int = 200
    n_out: int = 100
    w: float = 1.0  # w > 1은 분포를 좁히므로 보조 분석에만(5.2)
    ess_min_frac: float = 0.1
    positivity: tuple[float, float] = (0.05, 0.95)  # p(a=발관 | H)가 이 범위 밖이면 표시
    chunk: int = 50  # 제안 표본을 이만큼씩 생성(긴 질의 집합의 메모리)
    batch_size: int = 4
    max_history: int | None = 1024


def effective_sample_size(weights: np.ndarray) -> float:
    s = weights.sum()
    if s <= 0:
        return 0.0
    p = weights / s
    return float(1.0 / np.square(p).sum())


def resample(weights: np.ndarray, n: int, gen: torch.Generator) -> np.ndarray:
    """가중치에 비례해 n개 복원 추출한 위치."""
    p = torch.as_tensor(weights / weights.sum(), dtype=torch.float64)
    return torch.multinomial(p, n, replacement=True, generator=gen).numpy()


class GuidedSampler:
    def __init__(self, base: ProFITi, clf: StrategyClassifier, fs, variables, device: torch.device,
                 cfg: GuidanceConfig = GuidanceConfig()):
        if base.cfg.n_strategies:
            raise ValueError("guidance의 기반 모델은 전략 조건이 없는 p(Y|H) 모델이어야 한다.")
        if not clf.uses_grid or not variables:
            raise ValueError("이력만 보는 positivity 분류기 p(a|H)는 guidance에 쓸 수 없다.")
        self.base, self.clf, self.fs, self.device, self.cfg = base.eval(), clf.eval(), fs, device, cfg
        self.var_codes = [fs.out_codes[v] for v in variables]
        self.ss_code = fs.out_codes["support_state"]
        self.pairs = grid_pairs(self.var_codes) + [(1.0, self.ss_code)]
        self.T, self.V = len(GRID_HOURS), len(self.var_codes)

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        """사례별 [n_out, Q_원래] 정규화 표본(실패하면 NaN)과 진단. strategies: 사례별 0(발관)/1(유지)."""
        cfg = self.cfg
        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        for s in range(0, len(examples), cfg.batch_size):
            chunk = examples[s : s + cfg.batch_size]
            prep = [ensure_queries(ex, self.pairs) for ex in chunk]
            batch = collate_examples([p[0] for p in prep], max_queries=None, max_history=cfg.max_history,
                                     pad_multiple=64).to(self.device)
            B = len(chunk)
            ctx = self.clf.context(*self.base.encoder.encode_history(batch))  # [B, d]
            props = torch.cat([self.base.sample(batch, min(cfg.chunk, cfg.n_proposals - k), generator=gen)
                               for k in range(0, cfg.n_proposals, cfg.chunk)])  # [M, B, Q]
            M = props.shape[0]
            idx = torch.as_tensor(np.stack([p[1] for p in prep]), device=props.device)  # [B, T·V + 1]
            picked = props.gather(-1, idx.unsqueeze(0).expand(M, -1, -1))  # [M, B, T·V + 1]
            grid = picked[..., : self.T * self.V].reshape(M * B, self.T, self.V)
            logit = self.clf(ctx.unsqueeze(0).expand(M, -1, -1).reshape(M * B, -1), grid).reshape(M, B)
            a = torch.as_tensor(np.asarray(strategies[s : s + B]), device=logit.device)
            logp = StrategyClassifier.log_prob(logit, a.unsqueeze(0).expand(M, -1)).cpu().numpy()  # [M, B]
            ss1 = self.fs.to_raw("support_state", picked[..., -1].cpu().numpy())  # [M, B]
            props_np = props.cpu().numpy()
            for b, ex in enumerate(chunk):
                ab = int(a[b])
                ok = ss1[:, b] < 4 if ab == 0 else ss1[:, b] == 4
                p_a = np.exp(logp[:, b])
                p_ext = float(np.mean(p_a if ab == 0 else 1.0 - p_a))
                w = np.where(ok, np.exp(cfg.w * logp[:, b]), 0.0)
                ess = effective_sample_size(w)
                q = len(ex.query_time)
                if w.sum() > 0:
                    out = props_np[resample(w, cfg.n_out, gen), b, :q]
                else:
                    out = np.full((cfg.n_out, q), np.nan, dtype=np.float32)
                outs.append(out)
                diags.append({
                    "strategy": ab,
                    "p_extubation_given_H": p_ext,
                    "discard_frac": float(1.0 - ok.mean()),
                    "ess": ess,
                    "ess_frac": ess / M,
                    "low_ess": ess < cfg.ess_min_frac * M,
                    "positivity_flag": not (cfg.positivity[0] <= p_ext <= cfg.positivity[1]),
                    "failed": bool(w.sum() <= 0),
                })
        return outs, diags
