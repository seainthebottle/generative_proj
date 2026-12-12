"""모델 입력 형식: 사례(CaseExample)와 배치(ForecastBatch).

값은 모두 4.1의 변수 유형별 변환과 중심/척도를 거친 정규화 값이다. 변환·dequantization은
features 단계(M2)에서 하고, 이 모듈은 정해진 형식의 텐서를 묶고 장치로 옮기는 일만 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np
import torch


@dataclass
class CaseExample:
    """판단 사례 하나(한 환자의 한 t₀).

    - hist_*: 48시간 이력 토큰(4.1). hist_var는 1부터 시작하는 이력 변수 ID(0은 padding).
    - static / static_cat: 정적 공변량(연속·이진 값 / 범주 ID).
    - anchor: 출력 변수별 [마지막 값, log1p(경과 시간), 관측 여부] (4.2).
    - query_*: t₀ 이후 (0, 24h]의 질의. query_var는 0부터 시작하는 출력 변수 번호.
      학습·평가에서는 query_value에 실제 관측값이 들어 있고, 생성에서는 무시된다.
    - strategy: 관찰된 전략(0 발관, 1 유지). 전략 조건 모델에서만 쓴다. 모르면 -1.
    - group_id: 환자 단위 분할·집계용 ID. 모델 입력에는 쓰지 않는다.
    - state_path: 1..24시간의 상태 경로 [24](0..4 support_state, 5 사망, -1 모름). 이산 상태 사슬
      (ModelConfig.discrete_states)의 학습 목표이며, 생성에서는 무시된다. 없으면 None.
    """

    hist_var: np.ndarray
    hist_value: np.ndarray
    hist_feat: np.ndarray
    static: np.ndarray
    static_cat: np.ndarray
    anchor: np.ndarray
    query_time: np.ndarray
    query_var: np.ndarray
    query_value: np.ndarray
    strategy: int = -1
    group_id: int = -1
    state_path: np.ndarray | None = None
    abrupt: float = float("nan")  # 급변 점수 s(features/abrupt.py). 학습 목표·조건, 생성에서는 예측기가 뽑는다. 모르면 NaN
    abrupt_pre: np.ndarray | None = None  # 급변 점수 예측기 입력: t₀ 이전 구간 통계(CaseAssembler.abrupt_pre). 없으면 None
    # 처치 경로 [24](진정제 + 2·승압제, −1 모름) 또는 처치 채널 [24, K](data/therapy.py). 처치 사슬의 학습 목표
    treat_path: np.ndarray | None = None
    treat0: int | np.ndarray = -1  # t₀ 직전 1시간 창의 처치 범주(이력, −1 모름). 처치 채널이면 [K]


@dataclass
class ForecastBatch:
    hist_var: torch.Tensor  # [B, H] long, 0 = padding
    hist_value: torch.Tensor  # [B, H]
    hist_feat: torch.Tensor  # [B, H, F_h]
    hist_mask: torch.Tensor  # [B, H] bool, True = 실제 토큰
    static: torch.Tensor  # [B, S]
    static_cat: torch.Tensor  # [B, C] long
    anchor: torch.Tensor  # [B, V_out, 3]
    query_time: torch.Tensor  # [B, Q] hours
    query_var: torch.Tensor  # [B, Q] long
    query_value: torch.Tensor  # [B, Q]
    query_mask: torch.Tensor  # [B, Q] bool, True = 실제 질의
    strategy: torch.Tensor  # [B] long, -1 = 미지정
    group_id: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    state_path: torch.Tensor = field(default_factory=lambda: torch.empty(0, 24, dtype=torch.long))  # [B, 24], -1 = 모름
    abrupt: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [B] 급변 점수, NaN = 모름
    abrupt_pre: torch.Tensor = field(default_factory=lambda: torch.empty(0, 0))  # [B, P] 예측기 입력, P = 0이면 없음
    treat_path: torch.Tensor = field(default_factory=lambda: torch.empty(0, 24, dtype=torch.long))  # [B, 24(, K)], −1 모름
    treat0: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))  # [B(, K)], −1 모름

    def to(self, device: torch.device | str) -> "ForecastBatch":
        return ForecastBatch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    @property
    def batch_size(self) -> int:
        return self.query_time.shape[0]


def _pad_1d(arrays: list[np.ndarray], length: int, dtype, fill=0) -> np.ndarray:
    out = np.full((len(arrays), length), fill, dtype=dtype)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
    return out


def collate_examples(
    examples: list[CaseExample],
    max_queries: int | None = None,
    max_history: int | None = None,
    rng: np.random.Generator | None = None,
    pad_multiple: int = 1,
    *,
    history_rng: np.random.Generator | None = None,
    history_drop: float = 0.0,
    history_min_fraction: float = 1.0,
) -> ForecastBatch:
    """사례 목록을 padding한 배치로 묶는다.

    - max_queries: 사례당 질의 상한 Q(5.2). 넘으면 rng로 무작위 선택한다.
    - max_history: 이력 토큰 상한. 넘으면 가장 최근 토큰만 남긴다(이력은 시간순이라고 가정).
    - pad_multiple: Q·H를 이 배수로 올려 padding한다. 텐서 크기의 종류가 줄어 MPS의 크기별
      그래프 캐시가 커지는 것을 막는다. padding 칸은 mask로 빠지므로 결과는 같다.
    """
    rng = rng if rng is not None else np.random.default_rng()

    q_time, q_var, q_val = [], [], []
    for ex in examples:
        n = len(ex.query_time)
        if max_queries is not None and n > max_queries:
            idx = np.sort(rng.choice(n, size=max_queries, replace=False))
        else:
            idx = np.arange(n)
        q_time.append(ex.query_time[idx])
        q_var.append(ex.query_var[idx])
        q_val.append(ex.query_value[idx])

    h_var, h_val, h_feat = [], [], []
    for ex in examples:
        length = len(ex.hist_var)
        keep = length if max_history is None else min(length, max_history)
        selection = slice(length - keep, None)
        if history_rng is not None and keep:
            if history_min_fraction < 1.0:
                keep = max(1, int(np.ceil(keep * history_rng.uniform(history_min_fraction, 1.0))))
            selection = slice(length - keep, None)
            if history_drop > 0.0:
                retained = history_rng.random(keep) >= history_drop
                retained[-1] = True
                selection = np.flatnonzero(retained) + length - keep
        h_var.append(ex.hist_var[selection])
        h_val.append(ex.hist_value[selection])
        h_feat.append(ex.hist_feat[selection])

    def _round(n):
        return -(-max(1, n) // pad_multiple) * pad_multiple

    Q = _round(max(len(t) for t in q_time))
    H = _round(max(len(v) for v in h_var))
    n_feat = examples[0].hist_feat.shape[-1] if examples[0].hist_feat.ndim == 2 else 0

    hist_feat = np.zeros((len(examples), H, n_feat), dtype=np.float32)
    for i, f in enumerate(h_feat):
        hist_feat[i, : len(f)] = f

    paths = [ex.state_path for ex in examples]
    if any(p is not None for p in paths):
        state_path = np.stack([np.full(24, -1) if p is None else np.asarray(p) for p in paths]).astype(np.int64)
    else:
        state_path = np.full((len(examples), 24), -1, dtype=np.int64)

    q_len = np.array([len(t) for t in q_time])
    h_len = np.array([len(v) for v in h_var])

    return ForecastBatch(
        hist_var=torch.from_numpy(_pad_1d(h_var, H, np.int64)),
        hist_value=torch.from_numpy(_pad_1d(h_val, H, np.float32)),
        hist_feat=torch.from_numpy(hist_feat),
        hist_mask=torch.from_numpy(np.arange(H)[None, :] < h_len[:, None]),
        static=torch.from_numpy(np.stack([ex.static for ex in examples]).astype(np.float32)),
        static_cat=torch.from_numpy(np.stack([ex.static_cat for ex in examples]).astype(np.int64)),
        anchor=torch.from_numpy(np.stack([ex.anchor for ex in examples]).astype(np.float32)),
        query_time=torch.from_numpy(_pad_1d(q_time, Q, np.float32)),
        query_var=torch.from_numpy(_pad_1d(q_var, Q, np.int64)),
        query_value=torch.from_numpy(_pad_1d(q_val, Q, np.float32)),
        query_mask=torch.from_numpy(np.arange(Q)[None, :] < q_len[:, None]),
        strategy=torch.tensor([ex.strategy for ex in examples], dtype=torch.long),
        group_id=torch.tensor([ex.group_id for ex in examples], dtype=torch.long),
        state_path=torch.from_numpy(state_path),
        abrupt=torch.tensor([float(getattr(ex, "abrupt", float("nan"))) for ex in examples], dtype=torch.float32),
        abrupt_pre=_stack_pre(examples),
        **_stack_treat(examples),
    )


def _stack_treat(examples) -> dict:
    """처치 경로·t₀ 직전 처치. 처치 채널([24, K])이 하나라도 있으면 모두 [24, K]로(없는 사례는 −1)."""
    tps = [getattr(ex, "treat_path", None) for ex in examples]
    K = next((np.shape(t)[1] for t in tps if t is not None and np.ndim(t) == 2), None)
    if K is None:
        return {"treat_path": torch.from_numpy(np.stack([np.full(24, -1) if t is None else np.asarray(t)
                                                         for t in tps]).astype(np.int64)),
                "treat0": torch.tensor([int(getattr(ex, "treat0", -1)) for ex in examples], dtype=torch.long)}
    t0 = [getattr(ex, "treat0", None) for ex in examples]
    return {"treat_path": torch.from_numpy(np.stack([np.full((24, K), -1) if t is None else np.asarray(t)
                                                     for t in tps]).astype(np.int64)),
            "treat0": torch.from_numpy(np.stack([np.full(K, -1) if np.ndim(a) == 0 else np.asarray(a)
                                                 for a in t0]).astype(np.int64))}


def _stack_pre(examples) -> torch.Tensor:
    pre = [getattr(ex, "abrupt_pre", None) for ex in examples]
    if all(p is None for p in pre):
        return torch.zeros(len(examples), 0)
    dim = next(len(p) for p in pre if p is not None)
    return torch.from_numpy(np.stack([np.zeros(dim) if p is None else np.asarray(p) for p in pre]).astype(np.float32))
