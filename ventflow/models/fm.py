"""Conditional Flow Matching Model

ProFITi(정규화 흐름)와 같은 이력 인코더·질의별 조건 h_k·(시각, 변수) 정렬·상태/처치 사슬을 쓰고, 연속 질의를
내는 부분만 바꾼다. 흐름 f 대신 질의 집합 위의 velocity 네트워크 v_θ(y_τ, τ; h)를 학습한다.

- 경로(조건부 최적 수송, 선형 보간): y_τ = (1 − τ)·z + τ·y, z ~ N(0, I), τ ~ U(0, 1). 목표 속도 u = y − z.
- 학습 목적(Conditional Flow Matching): E_{τ,z} Σ_k ‖v_θ(y_τ, τ; h)_k − u_k‖² (연속 질의만).
- 생성: dy/dτ = v_θ(y, τ; h), y(0) = z를 τ = 0 → 1로 중점법(midpoint) 적분한다.
- classifier-free guidance: 조건 c = (전략 a, 상태 경로 S, 처치 경로 T). 학습 때 확률 cfg_drop으로 c를 통째로
  "모름"으로 바꾸고(전략 null 임베딩, 경로는 모름 토큰), 생성 때 v_w = v(· | H, ∅) + w·(v(· | H, c) − v(· | H, ∅))를
  쓴다. 전략만 빼면 전략이 정한 상태 경로(발관 = 침습 환기 아님)를 통해 무조건 쪽도 전략을 알아 guidance가 효과가
  없다(합성 시험에서 확인). w = 1이면 조건부 속도 그대로다.
- velocity 네트워크는 질의끼리 self-attention해 질의 사이 의존(결합 분포)을 표현한다(ProFITi의 SITA에 해당).
  padding과 상태·사망 질의(사슬이 낸다)는 attention에서 뺀다.

정확한 로그우도를 내지 않으므로 학습·epoch 선택의 "흐름 NLL" 자리에는 CFM 손실(−½·제곱 오차 합)을 둔다.
모델 비교는 표본 기반 지표(격자 상태 Brier, event, CRPS)로 한다.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .encoder import ProFITiConfig, _safe_padding_mask


class TauEncoding(nn.Module):
    """τ ∈ [0, 1]의 sinusoidal 특성 → d차원."""

    def __init__(self, d: int, n_freq: int = 16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000.0), n_freq)), persistent=False)
        self.proj = nn.Sequential(nn.Linear(2 * n_freq, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        ang = tau.unsqueeze(-1) * self.freqs
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))


class VelocityField(nn.Module):
    """v_θ(y_τ, τ; h): 질의 집합 [N, Q] → 속도 [N, Q]."""

    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        d = cfg.d_model
        self.y_in = nn.Linear(1, d)
        self.tau = TauEncoding(d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, num_layers=int(getattr(cfg, "fm_layers", 3)), enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, y: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """y [N, Q], tau [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → v [N, Q](mask 밖은 0)."""
        x = h + self.y_in(y.unsqueeze(-1)) + self.tau(tau).unsqueeze(1)
        x = self.layers(x, src_key_padding_mask=_safe_padding_mask(mask))
        v = self.out(x).squeeze(-1)
        return torch.where(mask, v, torch.zeros_like(v))


def cfm_loss(field: VelocityField, y: torch.Tensor, h: torch.Tensor, mask: torch.Tensor,
             generator: torch.Generator | None = None) -> torch.Tensor:
    """사례별 CFM 손실의 합. -1/2·Σ_k ‖v_θ(y_τ, τ; h)_k − (y_k − z_k)‖² (연속 질의만).
    y: [N, Q] 연속 질의, h: [N, Q, d] 조건, mask: [N, Q] bool(연속 질의), generator: 난수 생성기
    """
    N = y.shape[0]
    tau = torch.rand(N, generator=generator).to(y.device, y.dtype) # τ ~ U(0, 1)
    z = torch.randn(y.shape, generator=generator).to(y.device, y.dtype) # z ~ N(0, I)
    y0 = torch.where(mask, y, torch.zeros_like(y)) # padding 질의는 0으로 두어 항등 변환이 되게 한다
    yt = (1 - tau[:, None]) * z + tau[:, None] * y0 # y_τ = (1 − τ)·z + τ·y
    v = field(torch.where(mask, yt, torch.zeros_like(yt)), tau, h, mask) # v_θ(y_τ, τ; h)
    err = torch.where(mask, (v - (y0 - z)) ** 2, torch.zeros_like(v)) # 연속 질의만 제곱 오차를 계산
    return -0.5 * err.sum(-1)


@torch.no_grad()
def integrate(field: VelocityField, z: torch.Tensor, h: torch.Tensor, mask: torch.Tensor, steps: int = 16,
              h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
    """dy/dτ = v(y, τ)를 τ = 0 → 1로 중점법 적분. h_null을 주면 classifier-free guidance(세기 w)."""
    def vel(y, tau):
        t = torch.full((y.shape[0],), tau, device=y.device, dtype=y.dtype)
        v = field(y, t, h, mask)
        if h_null is not None and w != 1.0:
            v0 = field(y, t, h_null, mask)
            v = v0 + w * (v - v0)
        return v

    y = torch.where(mask, z, torch.zeros_like(z))
    dt = 1.0 / steps
    for k in range(steps):
        tau = k * dt
        mid = y + 0.5 * dt * vel(y, tau)
        y = y + dt * vel(mid, tau + 0.5 * dt)
    return torch.where(mask, y, torch.zeros_like(y))
