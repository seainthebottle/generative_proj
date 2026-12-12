"""전략 조건 모델의 생성과 정합성 필터(project_plan.md 5.1, 7장 전략 조건 점검).

같은 H에 전략 a를 조건으로 넣어 생성하고, 첫 1시간 support_state가 전략과 모순되는 표본을 버린다.
- a = 0(발관)인데 +1h support_state가 4(침습 환기)
- a = 1(유지)인데 +1h support_state가 4가 아님
+1h에 사망한 표본은 두 전략 모두와 맞는다(상태 제약의 허용 상태 FIRST_ALLOWED와 같은 정의). 사망 표본의
support_state 칸은 직전 상태(t₀ 직전 = 침습 환기 4)로 채워지므로 death 질의를 함께 봐야 한다.
부족한 표본은 최대 max_rounds번까지 더 뽑아 채운다. 그래도 모자라면 남은 만큼만 돌려주고(나머지 NaN),
하나도 없으면 실패로 표시한다. 사례별로 버린 비율(뽑은 표본 중 모순 비율)을 기록한다.

전략 조건이 없는 p(Y|H) 모델은 필터 없이 그대로 생성한다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from ventflow.guidance.grid import ensure_queries
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.batch import CaseExample


def consistent_first_hour(ss1_raw: np.ndarray, strategy: int, dead1: np.ndarray | None = None) -> np.ndarray:
    """+1h support_state(원래 단위)가 전략과 맞는지. dead1(+1h 사망 여부)이 참이면 전략과 상관없이 맞다."""
    ok = ss1_raw < 4 if strategy == 0 else ss1_raw == 4
    return ok if dead1 is None else ok | np.asarray(dead1, dtype=bool)


def first_hour_pairs(fs) -> list[tuple[float, int]]:
    """정합성 판정에 쓰는 +1h 질의: support_state와(있으면) death."""
    pairs = [(1.0, fs.out_codes["support_state"])]
    if "death" in fs.out_codes:
        pairs.append((1.0, fs.out_codes["death"]))
    return pairs


def first_hour_ok(fs, values: np.ndarray, strategy: int) -> np.ndarray:
    """values [M, 1 or 2]: first_hour_pairs 순서의 +1h 정규화 값. 표본별 정합 여부 [M]."""
    ss1 = fs.to_raw("support_state", values[:, 0])
    dead1 = fs.to_raw("death", values[:, 1]) >= 0.5 if values.shape[1] > 1 else None
    return consistent_first_hour(ss1, strategy, dead1)


@dataclass
class FilterConfig:
    enabled: bool = True
    max_rounds: int = 4
    batch_size: int = 16
    max_history: int | None = 1024


class ConditionalSampler:
    def __init__(self, model: ForecastModel, fs, device: torch.device, cfg: FilterConfig = FilterConfig()):
        self.model, self.fs, self.device, self.cfg = model.eval(), fs, device, cfg
        self.conditional = model.cfg.n_strategies > 0
        self.pairs = first_hour_pairs(fs)

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, n: int, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        """사례별 [n, Q_원래] 정규화 표본(모자란 행은 NaN)과 진단.

        strategies: 사례별 생성 전략(0/1). 전략 조건 모델이 아니면 None.
        """
        if self.conditional and strategies is None:
            raise ValueError("전략 조건 모델에는 생성할 전략이 필요하다.")
        cfg = self.cfg
        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        for s in range(0, len(examples), cfg.batch_size):
            chunk = examples[s : s + cfg.batch_size]
            strat = [None] * len(chunk) if not self.conditional else [int(a) for a in strategies[s : s + len(chunk)]]
            prep = [ensure_queries(ex, self.pairs) for ex in chunk]
            exs = [replace(p[0], strategy=a) if a is not None else p[0] for p, a in zip(prep, strat)]
            batch = collate_examples(exs, max_queries=None, max_history=cfg.max_history, pad_multiple=64).to(self.device)
            kept = [[] for _ in chunk]
            n_ok = np.zeros(len(chunk), dtype=int)
            drawn = 0
            rounds = cfg.max_rounds if (self.conditional and cfg.enabled) else 1
            for _ in range(rounds):
                samp = self.model.sample(batch, n, generator=gen).cpu().numpy()  # [n, B, Q]
                drawn += n
                for b, ex in enumerate(chunk):
                    q = len(ex.query_time)
                    if strat[b] is None:
                        kept[b].append(samp[:, b, :q])
                        n_ok[b] += n
                        continue
                    ok = first_hour_ok(self.fs, samp[:, b, prep[b][1]], strat[b])
                    n_ok[b] += int(ok.sum())
                    kept[b].append(samp[ok, b, :q] if cfg.enabled else samp[:, b, :q])
                if all(sum(len(k) for k in kb) >= n for kb in kept):
                    break
            for b, ex in enumerate(chunk):
                arr = np.concatenate(kept[b])[:n] if kept[b] else np.zeros((0, len(ex.query_time)), np.float32)
                if len(arr) < n:
                    arr = np.concatenate([arr, np.full((n - len(arr), len(ex.query_time)), np.nan, np.float32)])
                outs.append(arr)
                diags.append({
                    "strategy": strat[b] if strat[b] is not None else -1,
                    "discard_frac": float(1 - n_ok[b] / drawn) if strat[b] is not None else float("nan"),
                    "n_kept": int(np.isfinite(arr).all(axis=1).sum()),
                    "failed": bool(not np.isfinite(arr).any()),
                })
        return outs, diags
