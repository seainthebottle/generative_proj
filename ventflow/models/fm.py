"""Conditional Flow Matching Model
참고 교재 [REF 3]: Lipman et al., "Flow Matching Guide and Code", arXiv:2412.06264 (2024).
ForecastModel(models/model.py)에는 FMGenerator(맨 아래)가 cfg.generator = "fm"으로 등록되어 붙는다. 
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .config import ModelConfig
from .encoder import _safe_padding_mask
from .generator import ContinuousGenerator, register


class TauEncoding(nn.Module):
    """τ ∈ [0, 1]의 sinusoidal 특성 → d차원."""

    def __init__(self, d: int, n_freq: int = 16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000.0), n_freq)), persistent=False)
        self.proj = nn.Sequential(nn.Linear(2 * n_freq, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        ang = tau.unsqueeze(-1) * self.freqs
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))


# [변경 이유] 처음(v10)에는 이 구조를 썼으나 쓰지 않게 되었다. 질의끼리 attention하면 "자주 측정된 환자 = 중증"이라는
#   측정 패턴까지 배워서, 매시간 격자로 생성할 때 값이 중증 쪽으로 쏠렸기 때문이다. 예전 체크포인트를 읽으려고 남겨 둔다.
class VelocityField(nn.Module):
    """u^θ_τ(X_τ | h)(식 4.86): 질의 집합 [N, Q] → 속도 [N, Q](attn 구조)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.y_in = nn.Linear(1, d)
        self.tau = TauEncoding(d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, num_layers=int(getattr(cfg, "fm_layers", 3)), enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x_t: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x_t = X_τ [N, Q], tau = τ [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → u^θ_τ [N, Q](mask 밖은 0)."""
        hid = h + self.y_in(x_t.unsqueeze(-1)) + self.tau(tau).unsqueeze(1)
        hid = self.layers(hid, src_key_padding_mask=_safe_padding_mask(mask))
        u = self.out(hid).squeeze(-1)
        return torch.where(mask, u, torch.zeros_like(u))


# [변경 이유] attn 구조의 쏠림을 막으려고 v12에서 바꿨다. 값의 중심은 다른 질의를 보지 않는 g가 정하게 하고, 측정 패턴은
#   평균이 0인 잔차에 곱해지는 α에만 들어가게 해서, 측정 패턴이 상관에는 쓰이되 중심을 옮기지는 못하게 했다.
class MixVelocityField(nn.Module):
    """u^θ_τ(X_τ | h)_k = g(X_τ,k, τ, h_k) + c(h_k, τ) · Σ_{j≠k} α_kj(h, τ) · (X_τ,j - τ·m(h_j)).

    - g: pointwise 잔차 MLP(fm_layers개 블록). 자기 질의만 보므로 측정 패턴을 보지 않는다. 분포의 중심을 정한다.
    - m: 평균 head. h_j만 보고 m(h_j) ≈ E[X_1,j | h_j]를 회귀로 배운다(aux_loss, 명제 1 식 4.25–4.26). τ·m(h_j)는
      E[X_τ,j | h]의 추정이다(E[X_0] = 0). mixing 안에서는 gradient를 끊는다.
    - α: SITA처럼 tanh 점수를 행마다 1 + Σ|점수|로 나눠 Σ_j |α_kj| < 1로 묶은 mixing 계수. 다른 질의의 존재는
      여기에만 들어간다. 정규분포 목표의 주변 속도 u_τ(x) = (E[X_1 | X_τ = x] - x)/(1 - τ)(식 4.56)는 x에 대해
      아핀이므로, 선형 mixing으로 상관을 표현할 수 있다.
    - c: 질의별 mixing 세기(h_k, τ의 선형 head).
    출력 head(g의 마지막 층과 c)는 0으로 초기화해 학습 시작 때 속도가 0이다(생성이 항등).

    therapy_film(re_v22): h는 [조건 d | 처치 표현 d](models/states.py TherapyWindow)를 이어 붙인 [N, Q, 2d]다. 처치 표현은
    조건에 더해지고(e_add) g의 블록마다 FiLM(hid·(1 + γ) + β)으로 들어간다. 모두 0으로 시작해 처음엔 처치를 안 쓴 것과 같다.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.y_in = nn.Linear(1, d)
        self.tau = TauEncoding(d)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.dim_ff), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.dim_ff, d))
            for _ in range(int(getattr(cfg, "fm_layers", 3)))
        )
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.mean = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        d_attn = int(getattr(cfg, "d_attn", 32))
        self.q = nn.Linear(d, d_attn)
        self.k = nn.Linear(d, d_attn)
        self.scale = 1.0 / math.sqrt(d_attn)
        self.mix_gain = nn.Linear(d, 1)
        self.d = d
        self.film = bool(getattr(cfg, "therapy_film", False))
        zero = [self.out[1], self.mix_gain]
        if self.film:
            self.e_add = nn.Linear(d, d)
            self.films = nn.ModuleList(nn.Linear(d, 2 * d) for _ in self.blocks)
            zero += [self.e_add, *self.films]
        for lin in zero:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _split(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """h → (조건 [N, Q, d], 처치 표현 [N, Q, d] 또는 None)."""
        if not self.film:
            return h, None
        e = h[..., self.d:]
        return h[..., : self.d] + self.e_add(e), e

    def mean_of(self, h: torch.Tensor) -> torch.Tensor:
        """m(h_k) ≈ E[X_1,k | h_k](식 4.26): 질의별 조건부 평균 [N, Q]. h_k만 본다."""
        return self.mean(self._split(h)[0]).squeeze(-1)

    def aux_loss(self, x_1: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """평균 head의 사례별 제곱 오차 합 Σ_k (m(h_k) - X_1,k)² [N](연속 질의만). 조건부 매칭 손실(식 4.62)에서
        f = X_1로 둔 것이고, 최소점이 E[X_1 | h]다(정리 7 식 4.64). x_1 = X_1 [N, Q]."""
        err = (self.mean_of(h) - x_1) ** 2
        return torch.where(mask, err, torch.zeros_like(err)).sum(-1)

    def forward(self, x_t: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x_t = X_τ [N, Q], tau = τ [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → u^θ_τ [N, Q](mask 밖은 0)."""
        te = self.tau(tau).unsqueeze(1)  # [N, 1, d]
        h_in = h
        h, e = self._split(h)
        hid = h + self.y_in(x_t.unsqueeze(-1)) + te
        for i, blk in enumerate(self.blocks):
            x = hid
            if e is not None:  # 처치로 층마다 조절(FiLM)
                g, b = self.films[i](e).chunk(2, dim=-1)
                x = hid * (1 + g) + b
            hid = hid + blk(x)
        g = self.out(hid).squeeze(-1)  # pointwise: 자기 질의만 본다
        hc = h + te
        w = torch.tanh(self.q(hc) @ self.k(hc).transpose(1, 2) * self.scale)  # [N, Q, Q]
        Q = h.shape[1]
        off_diag = ~torch.eye(Q, dtype=torch.bool, device=h.device)
        pair = mask[:, :, None] & mask[:, None, :] & off_diag
        w = torch.where(pair, w, torch.zeros_like(w))
        alpha = w / (1.0 + w.abs().sum(-1, keepdim=True))  # Σ_j |α_kj| < 1
        r = x_t - tau[:, None] * self.mean_of(h_in).detach()  # 잔차 r_j = X_τ,j - τ·m(h_j) ≈ X_τ,j - E[X_τ,j | h]
        r = torch.where(mask, r, torch.zeros_like(r))
        mix = (alpha @ r.unsqueeze(-1)).squeeze(-1)
        u = g + self.mix_gain(hc).squeeze(-1) * mix
        return torch.where(mask, u, torch.zeros_like(u))


GP_JITTER = 1e-3  # Σ = (1 - δ)·K + δ·I: 같은 시각 중복 질의에서도 Cholesky가 되게 한다(대각은 1 그대로)

# 교재처럼 질의마다 독립인 잡음 N(0, I)를 쓰면 "1시간 전 값과 지금 값이 비슷하다" 같은 시간 상관을 속도장이 처음부터 만들어야 하는데, mix 구조로는 모자라 생성 경로가 실제보다 들쭉날쭉했다(v13).
# 그래서 v15에서 잡음 자체에 같은 변수의 시간 상관을 넣었다(N(0, Σ)).
# Nugget η도 시험했으나(v16) 생성 경로의 상관이 오히려 약해져 최종에서는 쓰지 않는다.
def gp_covariance(time: torch.Tensor, var: torch.Tensor, mask: torch.Tensor, rho: torch.Tensor,
                  ell: torch.Tensor, nugget: torch.Tensor | None = None, jitter: float = GP_JITTER,
                  mix: torch.Tensor | None = None) -> torch.Tensor:
    """상관 원천 분포 p = N(0, Σ)의 공분산 Σ [N, Q, Q](fm_noise = "gp", 모듈 설명 참고).

    time [N, Q](h), var [N, Q](변수 번호), mask [N, Q](True = flow 질의), rho·ell [V](변수별 공통 성분 비율, AR(1)
    시간 척도 h), nugget [V](η_v, None이면 0). 같은 변수의 서로 다른 flow 질의끼리
    K = (1 - η_v)·[ρ_v + (1 - ρ_v)·exp(-|Δt|/ℓ_v)], 대각 1, 그 밖의 짝은 0, mask 밖 질의는 단위 행렬 행이다.
    반환 Σ = (1 - δ)·K + δ·I(대각 1). K는 (1 - η)·(상수 커널 + 지수 커널) + η·I라 양의 준정부호다.
    mix [V, V](M = R^(1/2), 행 노름 1)를 주면 flow 질의의 모든 짝에 대해 K = Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)
    (linear model of coregionalization). K_w는 변수 w의 위 커널(nugget 포함, 대각 1)이다.
    """
    v = var.clamp(0, rho.shape[0] - 1)
    dt = (time[:, :, None] - time[:, None, :]).abs()
    eye = torch.eye(time.shape[1], dtype=dt.dtype, device=dt.device).expand_as(dt)
    both = mask[:, :, None] & mask[:, None, :]

    def kernel(r, l, nug):  # r·l·nug: 짝마다 쓸 변수의 모수 [N, Q, Q] 또는 스칼라
        k = r + (1 - r) * torch.exp(-dt / l)
        return k if nug is None else torch.where(eye > 0, k, k * (1 - nug))

    if mix is None:
        pair = (var[:, :, None] == var[:, None, :]) & both
        rv, lv = rho[v][:, :, None], ell[v][:, :, None]
        k = kernel(rv, lv, None if nugget is None else nugget[v][:, :, None])
    else:
        # [변경 이유] 다른 변수끼리의 상관(예: pH와 PaCO₂)도 잡음에 넣는 분기(v18). 아래 coregionalization_mix 참고.
        pair = both
        k = torch.zeros_like(dt)
        for w in range(mix.shape[1]):  # Σ_w m_w m_wᵀ ∘ K_w
            m = mix[v, w]  # [N, Q]
            if not torch.any(m != 0):
                continue
            kw = kernel(rho[w], ell[w], None if nugget is None else nugget[w])
            k = k + m[:, :, None] * m[:, None, :] * kw
    k = torch.where(pair, k, torch.zeros_like(k))
    return torch.where(pair, (1 - jitter) * k, torch.zeros_like(k)) + jitter * eye * pair + eye * ~pair


# 같은 변수의 시간 상관만 넣었더니(v15) 함께 움직여야 할 변수들이 따로 놀았다(예: pH가 내려갈 때 PaCO₂가 오르지 않음). 
# 그래서 변수 간 상관을 더했다. 두 상관을 단순히 가중합하면 서로를 덮어 버려서, 변수마다 자기 시간 상관을 가진 잡음을 만든 뒤 R^(1/2)로 섞는 방식(LMC)을 택했다. 
# 이렇게 하면 두 상관이 각각 유지된다.
def coregionalization_mix(R: torch.Tensor) -> torch.Tensor:
    """변수 간 상관 행렬 R(대각 1, 대칭 양의 준정부호) → 대칭 제곱근 M = R^(1/2). M Mᵀ = R이라 M의 행 norm은 1이다."""
    lam, U = torch.linalg.eigh(R.double())
    return (U @ torch.diag(lam.clamp_min(0).sqrt()) @ U.T).to(R.dtype)


def correlated_noise(eps: torch.Tensor, time: torch.Tensor, var: torch.Tensor, mask: torch.Tensor,
                     rho: torch.Tensor, ell: torch.Tensor, nugget: torch.Tensor | None = None,
                     mix: torch.Tensor | None = None) -> torch.Tensor:
    """독립 표준 정규 ε [N, Q] → X_0 = L·ε ~ N(0, Σ), L은 Σ(gp_covariance)의 Cholesky 인수(mask 밖은 ε 그대로).

    생성에서는 한 사례의 표본 n개가 같은 (time, var, mask)를 가지므로 서로 다른 행만 분해한다.
    가능하면 float64로 분해한다(MPS는 float32).
    """
    key = torch.cat([time, var.to(time.dtype), mask.to(time.dtype)], dim=-1)
    uniq, inv = torch.unique(key, dim=0, return_inverse=True)
    Q = time.shape[1]
    dt = torch.float32 if eps.device.type == "mps" else torch.float64
    sig = gp_covariance(uniq[:, :Q].to(dt), uniq[:, Q:2 * Q].long(), uniq[:, 2 * Q:] > 0.5, rho.to(dt), ell.to(dt),
                        None if nugget is None else nugget.to(dt), mix=None if mix is None else mix.to(dt))
    L = torch.linalg.cholesky(sig)[inv]  # [N, Q, Q]
    return (L @ eps.to(dt).unsqueeze(-1)).squeeze(-1).to(eps.dtype)


def make_velocity_field(cfg: ModelConfig) -> nn.Module:
    """cfg.fm_arch에 맞는 velocity 네트워크. 키가 없는 예전 체크포인트는 "attn"."""
    arch = getattr(cfg, "fm_arch", "attn")
    if arch == "attn":
        return VelocityField(cfg)
    if arch == "mix":
        return MixVelocityField(cfg)
    raise ValueError(f"fm_arch: {arch}")


# [상목] 학습에 필요한 CFM loss function
def cfm_loss(field: nn.Module, x_1: torch.Tensor, h: torch.Tensor, mask: torch.Tensor,
             generator: torch.Generator | None = None, noise=None) -> torch.Tensor:
    """사례별 Conditional Flow Matching(CFM) 손실의 -1/2배 [N]을 계산한다.

    계산하는 값:  -1/2 · Σ_k ( u^θ_τ(X_τ | h)_k - (X_1,k - X_0,k) )²     (식 2.9·4.86의 기댓값 안의 항. 연속형 질의 k만 합한다)

    어떤 손실인가: 교재 식 2.9(L^{OT,Gauss}_CFM)에 조건 h를 붙인 형태(식 4.86)다.
      - 경로: 직선(조건부 OT) 경로 X_τ = τ·X_1 + (1 - τ)·X_0 (§4.7 식 4.48). 그래서 목표 속도가 상수 X_1 - X_0다(식 4.33).
      - 원천: 가우시안 X_0 ~ p. noise가 없으면 식 2.9의 N(0, I), 있으면(fm_noise = "gp") 상관이 있는 N(0, Σ).
      식 2.9는 τ·X_0·X_1에 대한 기댓값인데, 이를 정확히 적분할 수 없으므로 사례마다 τ와 X_0를 하나씩 무작위로 뽑아
      그 한 점의 값으로 대신한다(Monte Carlo 추정, 식 4.32·Code 4). X_1은 그 사례의 실제 관측값이다. 하나하나는
      흔들리지만 배치·step에 걸쳐 평균하면 기댓값을 따라간다.

    부호: 손실에 -1/2을 곱해 "클수록 좋은" 값으로 돌려준다. NF의 로그밀도와 같은 자리(ForecastModel.log_prob)에 넣기 위해서다.
    mix 구조(MixVelocityField)면 평균 head의 회귀 오차 Σ_k (m(h_k) - X_1,k)² (식 4.62)도 함께 더한 뒤 -1/2을 곱한다.

    인자:
      field     속도장 네트워크 u^θ_τ (VelocityField 또는 MixVelocityField)
      x_1       X_1, 정렬된 질의 값 [N, Q]
      h         질의별 조건 [N, Q, d]
      mask      [N, Q] bool, True = 이 손실에 넣는 연속 질의(padding·상태 질의는 False)
      generator τ·ε를 뽑을 난수 생성기. 검증 때 고정 seed를 넘겨 매 epoch 같은 τ·X_0로 잰다
      noise     독립 표준 정규 ε [N, Q] → X_0 ~ p로 바꾸는 함수. None이면 X_0 = ε, 즉 p = N(0, I)
    """
    N = x_1.shape[0]
    # [상목] 1. τ ~ U[0, 1]을 사례마다 하나씩 뽑는다.
    tau = torch.rand(N, generator=generator).to(x_1.device, x_1.dtype) # τ ~ U[0, 1] (식 2.9)
    # [상목] 2. 독립 표준 정규 분포 ε ~ N(0, I) [N, Q]를 사례마다 하나씩 뽑는다.
    x_0 = torch.randn(x_1.shape, generator=generator).to(x_1.device, x_1.dtype) # ε ~ N(0, I) (식 2.9의 X_0)
    if noise is not None: x_0 = noise(x_0)  # X_0 ~ N(0, Σ): Σ는 질의 시각·변수로만 정해진다(X_1과 독립, 식 4.3의 독립 결합)
    # [상목] 3. X_τ = τ·X_1 + (1 - τ)·X_0(식 2.3, §4.7 식 4.48)를 계산한다.
    x_1 = torch.where(mask, x_1, torch.zeros_like(x_1)) # padding 질의는 0으로 두어 항등 변환이 되게 한다
    x_t = (1 - tau[:, None]) * x_0 + tau[:, None] * x_1 # X_τ = τ·X_1 + (1 - τ)·X_0 (식 2.3)
    # [상목] 4. u^θ_τ(X_τ | h) = field(X_τ, τ, h, mask)를 계산한다.
    u = field(torch.where(mask, x_t, torch.zeros_like(x_t)), tau, h, mask) # 신경망이 예측한 속도 u^θ_τ(X_τ | h) (식 4.86): 속도장 클래스의 forward를 호출 (x_t의 padding 질의는 0으로 두어 항등 변환이 되게 한다)
    # [상목] 5. 목표 속도 X_1 - X_0(식 2.9, §4.7 식 4.33)를 계산한다.
    dx_t = x_1 - x_0  # ψ̇_τ(X_0 | X_1) = X_1 - X_0 (식 2.6을 식 2.7에 대입 후 X_τ = τ·X_1 + (1 - τ)·X_0를 정리하면 나온다)
    # [상목] 6. 질의별 제곱 오차 (u^θ_τ(X_τ | h)_k - (X_1,k - X_0,k))² (식 2.9)
    sq_err = torch.where(mask, (u - dx_t) ** 2, torch.zeros_like(u))  # [N, Q]
    # [상목] 7. 사례별 합 = L_CFM(θ) = E_{τ, X_0, X_1} ‖u^θ_τ(X_τ | h) - (X_1 - X_0)‖² (식 2.9·4.86)의 사례별
    #    Monte Carlo 표본. 배치 평균이 L_CFM의 추정이다(연속 질의 성분만 합한다).
    cfm_sample = sq_err.sum(-1)  # [N]
    # [상목] 8. mix 구조(MixVelocityField)면 평균 head의 회귀 오차 Σ_k (m(h_k) - X_1,k)² (식 4.62)를 더한다.
    #    L_CFM에는 없는 항이다.
    objective = cfm_sample
    if hasattr(field, "aux_loss"):
        mean_sq_err = field.aux_loss(x_1, h, mask)  # [N]
        objective = objective + mean_sq_err
    # [상목] 9. NF 로그밀도 자리(ForecastModel.log_prob)에 넣으려고 -1/2을 곱해 "클수록 좋은" 값으로 돌려준다.
    return -0.5 * objective


# [상목] Flow ODE를 학습한 u^θ_τ로 적분해 X_1을 산출하는 함수. 
@torch.no_grad()
def integrate(field: nn.Module, x_0: torch.Tensor, h: torch.Tensor, mask: torch.Tensor, steps: int = 16,
              h_null: torch.Tensor | None = None, w: float = 1.0,
              h_tnull: torch.Tensor | None = None, w_t: float = 1.0, guidance=None) -> torch.Tensor:
    """ [상목] Flow ODE d/dτ ψ_τ = u^θ_τ(ψ_τ | h)(식 3.19)를 ψ_0 = X_0(= x_0)에서 τ = 0 → 1로 적분해 X_1을 산출한다.
    여기서는 [REF 3] 교재 12p.에 짧게 소개된 the second-order midpoint method(§3.4.2, Code 1의 step·Code 2)로 적분한다.
    X_{τ+Δ} = X_τ + Δ·u^θ_{τ+Δ/2}(X_τ + (Δ/2)·u^θ_τ(X_τ)), Δ = step_size = 1/steps.
    h_null을 주면 classifier-free guidance: ũ = (1 - w)·u^θ(· | ∅) + w·u^θ(· | c)(식 4.93).
    h_tnull(처치만 '모름'으로 둔 조건)을 주면 처치 guidance를 더한다: ũ += (w_t − 1)·(u^θ(· | c) − u^θ(· | c, 처치 ∅))."""

    # [상목] u^θ_τ(X_τ) 가 식에 두번 들어가므로 중간에 계산해 재사용한다. 
    def velocity(x_t, tau):
        tau_n = torch.full((x_t.shape[0],), tau, device=x_t.device, dtype=x_t.dtype)  # 사례마다 같은 τ [N]
        u = field(x_t, tau_n, h, mask)  # u^θ_τ(x | H, c) (식 4.93)
        if h_null is not None and w != 1.0:
            u_null = field(x_t, tau_n, h_null, mask)  # u^θ_τ(x | H, ∅) (식 4.93)
            u_c, u = u, u_null + w * (u - u_null)  # = (1 - w)·u_null + w·u (식 4.93)
        else:
            u_c = u
        if h_tnull is not None and w_t != 1.0:
            u = u + (w_t - 1.0) * (u_c - field(x_t, tau_n, h_tnull, mask))  # 처치가 만드는 차이만 키운다
        if guidance is not None:
            u = u + guidance(x_t, tau_n)
        return u

    x_t = torch.where(mask, x_0, torch.zeros_like(x_0))  # τ = 0에서 X_τ = X_0
    step_size = 1.0 / steps  # Δ (Code 2의 step_size)
    for k in range(steps):
        tau = k * step_size
        # X_τ + (Δ/2)·u^θ_τ(X_τ) (midpoint method, 교재 §3.4.2 Code 1의 step)
        x_mid = x_t + 0.5 * step_size * velocity(x_t, tau) 
        # X_{τ+Δ} = X_τ + Δ·u^θ_{τ+Δ/2}(x_mid) (midpoint method, 교재 §3.4.2 Code 1의 step)
        x_t = x_t + step_size * velocity(x_mid, tau + 0.5 * step_size)  
    return torch.where(mask, x_t, torch.zeros_like(x_t))  # τ = 1에서 X_τ = X_1


@register("fm") # 이 클래스는 "fm"으로 ForecastModel에 등록된다.
class FMGenerator(ContinuousGenerator):
    """Flow Matching generator: velocity 네트워크(field) + base noise(cfg.fm_noise) + 사전 중심 μ(cfg.fm_prior) + 적분 단계 수.

    ContinuousGenerator 인터페이스(ProFITiFlow와 같음)를 낸다. time·var [N, Q]는 정렬된 질의의 시각·변수,
    anchor [N, V_out, 3]는 출력 변수별 [마지막 정규화 값, log1p(경과 h), 관측 여부]다.
    - loss: 사례별 -1/2·CFM 손실 [N](식 2.9, NF의 로그밀도 자리).
    - decode: 원천 X_0 ~ p → ODE 적분 → X_1 [N, Q]. h_null을 주면 classifier-free guidance(세기 w, 식 4.93).
    - guidance_log_ratio: None. FM은 속도 결합(식 4.93)으로 guidance하므로 재표집에 쓸 밀도 비가 없다.
    μ를 빼고 더하는 일과 독립 표준 정규 ε → 원천 X_0 ~ p 변환이 모두 이 안에 있어, 학습과 생성이 같은 공간(X_1 - μ)과
    같은 원천 분포 p를 쓴다. 매개변수는 field에만 있다. field가 ForecastModel.flow 자체였던 예전 체크포인트의 키 "flow.*"는
    읽을 때 "flow.field.*"로 바꾼다(_legacy_keys).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.field = make_velocity_field(cfg)
        self.steps = int(getattr(cfg, "fm_steps", 16))  # 생성 때 적분 단계 수(evaluate.py가 바꿀 수 있다)
        self.prior = getattr(cfg, "fm_prior", "none")
        if self.prior not in ("none", "locf"):
            raise ValueError(f"fm_prior: {self.prior}")
        self.noise_kind = getattr(cfg, "fm_noise", "iid")
        # noise_kind가 독립 동일 정귭
        if self.noise_kind not in ("iid", "gp"):
            raise ValueError(f"fm_noise: {self.noise_kind}")
        if self.noise_kind == "gp":
            V = cfg.n_out_vars
            rho = torch.as_tensor(cfg.fm_noise_rho, dtype=torch.float32)
            ell = torch.as_tensor(cfg.fm_noise_ell, dtype=torch.float32)
            if rho.shape != (V,) or ell.shape != (V,):
                raise ValueError("fm_noise_rho·fm_noise_ell은 길이 n_out_vars여야 한다.")
            nug = torch.as_tensor(getattr(cfg, "fm_noise_nugget", ()) or (0.0,) * V, dtype=torch.float32)
            if nug.shape != (V,):
                raise ValueError("fm_noise_nugget은 비어 있거나 길이 n_out_vars여야 한다.")
            if (rho < 0).any() or (rho >= 1).any() or (ell <= 0).any() or (nug < 0).any() or (nug >= 1).any():
                raise ValueError("fm_noise_rho·fm_noise_nugget은 [0, 1), fm_noise_ell은 0보다 커야 한다.")
            # cfg에서 다시 만들므로 체크포인트에는 넣지 않는다
            self.register_buffer("rho", rho, persistent=False)
            self.register_buffer("ell", ell, persistent=False)
            self.register_buffer("nugget", nug, persistent=False)
            cross = getattr(cfg, "fm_noise_cross", ())
            if cross:
                R = torch.as_tensor(cross, dtype=torch.float64)
                if R.numel() != V * V:
                    raise ValueError("fm_noise_cross는 n_out_vars × n_out_vars여야 한다.")
                R = R.reshape(V, V)
                if (not torch.allclose(R, R.T, atol=1e-6) or not torch.allclose(R.diagonal(), torch.ones(V, dtype=R.dtype))
                        or torch.linalg.eigvalsh(R).min() < -1e-6):
                    raise ValueError("fm_noise_cross는 대각 1인 대칭 양의 준정부호 행렬이어야 한다.")
                self.register_buffer("mix", coregionalization_mix(R).float(), persistent=False)
            else:
                self.mix = None
        self._register_load_state_dict_pre_hook(self._legacy_keys)

    @staticmethod
    def _legacy_keys(state_dict, prefix, *_):
        """예전 체크포인트: field의 매개변수가 prefix 바로 아래에 있다 → prefix + "field."로 옮긴다."""
        for k in [k for k in state_dict if k.startswith(prefix) and not k.startswith(prefix + "field.")]:
            state_dict[prefix + "field." + k[len(prefix):]] = state_dict.pop(k)

    # 잡음이 0에서 출발하면 실제 값까지 옮겨야 할 거리가 멀어, 바로 다음 시각(0-1h) 예측이 특히 약했다.
    # 그래서 v13에서 출발점을 마지막 관측값으로 옮겼다. 모델은 절대값 대신 "마지막 값에서 얼마나 변하는가"만 배우면 된다.
    def prior_mean(self, anchor: torch.Tensor | None, var: torch.Tensor) -> torch.Tensor | None:
        """사전 중심 μ [N, Q](fm_prior = "locf"): 질의 변수의 마지막 정규화 관측값, 관측이 없으면 0. "none"이면 None.
        X_1 - μ 공간에서 배우는 것은 원천을 X_0 ~ N(μ, Σ)로 옮기는 것과 같다(위 변경 이유). μ는 이력에서만 정해지므로
        classifier-free guidance의 무조건 쪽(∅)에도 같은 μ를 쓴다."""
        if self.prior == "none":
            return None
        idx = var.clamp(0, anchor.shape[1] - 1).unsqueeze(-1).expand(-1, -1, anchor.shape[-1])
        a = torch.gather(anchor, 1, idx)  # [N, Q, 3]
        return a[..., 0] * a[..., 2]

    def base_noise(self, eps: torch.Tensor, time: torch.Tensor | None, var: torch.Tensor | None,
                   fmask: torch.Tensor) -> torch.Tensor:
        """독립 표준 정규 ε [N, Q] → 원천 X_0 ~ p. "iid"면 식 2.9의 p = N(0, I)(ε 그대로), "gp"면 질의 시각·변수로 정한
        p = N(0, Σ)."""
        if self.noise_kind == "iid":
            return eps
        if time is None or var is None:
            raise ValueError("fm_noise = 'gp'에는 질의 시각·변수(time, var)가 필요하다.")
        return correlated_noise(eps, time, var, fmask, self.rho, self.ell, self.nugget, self.mix)

    def loss(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
             var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
             generator: torch.Generator | None = None) -> torch.Tensor:
        """사례별 -1/2·CFM 손실 [N] (식 2.9). 
        X_1 - μ 공간에서 배운다. generator를 주면 τ·X_0를 그것으로 뽑는다(검증 손실 고정)."""
        mu = self.prior_mean(anchor, var)
        return cfm_loss(self.field, y if mu is None else y - mu, h, fmask, generator,
                        lambda eps: self.base_noise(eps, time, var, fmask))

    def decode(self, z: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
               var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
               h_null: torch.Tensor | None = None, w: float = 1.0,
               h_tnull: torch.Tensor | None = None, w_t: float = 1.0, guidance=None) -> torch.Tensor:
        """독립 표준 정규 ε(인자 z) [N, Q] → 원천 X_0 ~ p → flow ODE 적분(X_1 - μ 공간, 식 3.19) → μ를 더한
        X_1 [N, Q]."""
        x_0 = self.base_noise(z, time, var, fmask)  # X_0 ~ p
        mu = self.prior_mean(anchor, var)
        correction = None if guidance is None else guidance(self, time, var, fmask, mu)
        x_1 = integrate(self.field, x_0, h, fmask, self.steps, h_null, w, h_tnull, w_t, correction)
        return x_1 if mu is None else x_1 + torch.where(fmask, mu, torch.zeros_like(mu))

    def residuals(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, var: torch.Tensor,
                  anchor: torch.Tensor | None = None) -> torch.Tensor:
        """mix 구조의 조건부 잔차 e = (X_1 - μ) - m(h) ≈ (X_1 - μ) - E[X_1 - μ | h](식 4.26) [N, Q](fmask 밖은 NaN).
        상관 원천 p = N(0, Σ)의 모수 추정용(fit_fm_noise.py)."""
        if not hasattr(self.field, "mean_of"):
            raise ValueError("잔차에는 FM mix 구조(fm_arch = 'mix')가 필요하다.")
        mu = self.prior_mean(anchor, var)
        e = (y if mu is None else y - mu) - self.field.mean_of(h)
        return torch.where(fmask, e, torch.full_like(e, float("nan")))
