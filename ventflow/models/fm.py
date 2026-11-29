"""Conditional Flow Matching Model

참고 교재 [FMG]: Lipman et al., "Flow Matching Guide and Code", arXiv:2412.06264 (2024).
이 파일의 §·식·정리·Code 번호는 모두 이 교재의 것이고, 기호도 교재를 따른다.
  원천(source) X_0 ~ p, 목표(target) X_1 ~ q, 결합 π_{0,1}(§4.1, 식 4.3), 확률 경로 p_τ,
  흐름 ψ_τ, 속도장 u_τ, 학습하는 속도장 u^θ_τ, guidance 변수 Y와 무조건 ∅(§4.10).
교재의 흐름 시각 t는 여기서 τ로 쓴다. 이 저장소에서 t는 임상 시각(질의 시각 t_k, 단위 h)이기 때문이다.
코드의 변수 이름과의 대응: X_1 = y(한 사례의 연속 질의 값 [Q]), X_0 = z, X_τ = yt, u^θ_τ = field(…),
Y = h(질의별 조건 h_1, …, h_Q).

ProFITi(NF, models/nf.py)와 대등한 Flow Matching generator다. 이력 인코더·질의별 조건 h_k·(시각, 변수) 정렬·상태/처치 사슬은
공통 골격 ForecastModel(models/model.py)의 것을 같이 쓰고, 질의 집합 위의 속도장 u^θ_τ(X_τ | h)를 학습한다
(조건부 모델, §4.10.1 식 4.86).

- 확률 경로(조건부 OT·선형 경로, §2 식 2.3, §4.7 식 4.48): X_τ = τ·X_1 + (1 − τ)·X_0, τ ~ U[0, 1].
  조건부 흐름 ψ_τ(X_0 | X_1) = τ·X_1 + (1 − τ)·X_0의 속도는 ψ̇_τ(X_0 | X_1) = X_1 − X_0이다(식 4.33).
- 학습 목적(OT·Gauss CFM 손실, 식 2.9, 조건부 형태 식 4.86):
  L_CFM(θ) = E_{τ, X_0, X_1} ‖u^θ_τ(X_τ | h) − (X_1 − X_0)‖² (연속 질의 성분만 합한다).
  이 손실의 기울기는 FM 손실과 같고(정리 4, 식 4.24), 최소점은 주변 속도 u_τ(x) = E[X_1 − X_0 | X_τ = x]다(식 4.34).
- 생성: 흐름 ODE d/dτ ψ_τ(x) = u^θ_τ(ψ_τ(x) | h), ψ_0(x) = x(식 3.19)를 X_0 ~ p에서 τ = 0 → 1로 중점법
  (§3.4.2, Code 1·Code 2)으로 적분해 X_1 = ψ_1(X_0)을 얻는다.
- classifier-free guidance(§4.10.2): 조건 c = (전략 a, 상태 경로 S, 처치 경로 T). 학습 때 ξ ~ Bernoulli(cfg_drop)이면
  c를 통째로 ∅("모름")으로 바꾸고(식 4.94의 p_uncond = cfg_drop. 전략은 null 임베딩, 경로는 모름 토큰이며, 이력 H는
  늘 남긴다), 생성 때 ũ^θ_τ(x | H, c) = (1 − w)·u^θ_τ(x | H, ∅) + w·u^θ_τ(x | H, c)를 쓴다(식 4.93).
  전략만 빼면 전략이 정한 상태 경로(발관 = 침습 환기 아님)를 통해 무조건 쪽도 전략을 알아 guidance가 효과가
  없다(합성 시험에서 확인). w = 1이면 조건부 속도 그대로다.
- velocity 네트워크 구조(cfg.fm_arch).
  - "attn"(VelocityField, 예전 체크포인트의 기본): 질의끼리 self-attention하는 Transformer. padding과 상태·사망
    질의(사슬이 낸다)는 attention에서 뺀다. 각 질의의 속도가 다른 질의의 존재, 곧 "무엇이 언제 측정되었는가"를
    보므로, 실제 측정 시각으로 학습하고 모든 변수를 매시간 묻는 격자로 생성하면 학습 자료의 "잦은 측정 = 중증"
    패턴이 생성값의 중심을 중증 쪽으로 옮길 수 있다(encoder.py의 query_self_attn과 같은 문제).
  - "mix"(MixVelocityField): ProFITi NF의 affine + SITA 분업을 본떴다. 분포의 중심은 질의마다 자기 조건 h_k,
    자기 값 X_τ,k, τ만 보는 pointwise 네트워크가 정하고, 질의 사이의 상관은 다른 질의의 잔차
    r_j = X_τ,j − τ·m(h_j)에 거는 유계 선형 mixing이 맡는다. m(h_j)는 h_j만 보는 평균 head로, E[X_1,j | h_j]를
    보조 회귀 손실로 배운다(조건부 기대의 학습, 명제 1 식 4.25–4.26). E[X_0] = 0이므로
    E[X_τ,j | h] = τ·E[X_1,j | h]이고, τ·m(h_j)는 그 추정이다. 측정 패턴은 mixing 계수에만 들어가고 평균이 0인
    잔차에 곱해지므로 중심을 옮기기 어렵다.
    선형 mixing으로 충분한 근거(§4.8.1 식 4.56, 선형 경로의 α_τ = τ, σ_τ = 1 − τ를 대입):
    u_τ(x) = (E[X_1 | X_τ = x] − x) / (1 − τ). 조건부 목표 X_1 | h가 정규분포이면 E[X_1 | X_τ = x]가 x에 대해
    아핀이므로 u_τ도 x에 대해 아핀이다.
    mixing 계수는 다른 모든 질의의 점수 합으로 행 정규화하므로 질의가 많은 격자에서 조금 희석된다. 이웃만으로
    정규화하는 안(fm_mix_norm = "local")을 만들었으나, strategy_v12 격자 대 실제 시각 채점에서 희석의 몫이 작아
    학습하지 않고 지웠다(fm_plan.md 1b).

- 원천 분포 p(base noise, cfg.fm_noise): "iid"(기본)는 p = N(0, I)다(§2, §4.8.3의 가우시안 원천). 그러면 질의 사이
  상관은 모두 속도장이 새로 만들어야 하는데, mix 구조의 mixing은 이를 충분히 만들지 못했다(strategy_v12·v13에서
  같은 변수 1시간 lag 상관과 "2시간 연속" 기준 event가 관측보다 작음). "gp"는 같은 변수의 질의끼리 상관이 있는
  가우시안 과정 p = N(0, Σ)에서 X_0를 뽑는다: k ≠ j이면
  Σ_kj = Cov(X_0,k, X_0,j) = (1 − η_v)·[ρ_v + (1 − ρ_v)·exp(−|t_k − t_j| / ℓ_v)](사례 공통 성분 + 시간 AR(1), η_v는 질의마다
  독립인 nugget 비율: 측정 잡음처럼 바로 옆 시각끼리도 상관이 1보다 작은 부분), 다른 변수끼리는 0, 대각은 1이라
  질의별 주변 분포는 iid와 같다. η_v·ρ_v·ℓ_v는 학습 전에 조건부 잔차에서 추정해 고정한다(fit_fm_noise.py).
  Σ는 질의 시각·변수(조건 h의 일부)로만 정해지고 X_1을 보지 않으므로, h가 주어졌을 때 결합은 독립 결합
  π_{0,1} = p ⊗ q로 남는다(§4.1 식 4.3). 또 Σ가 양의 정부호(jitter)라 p는 어디서나 양인 C¹ 밀도이므로, 주변 속도가
  p에서 q로 가는 경로를 생성한다는 정리 6의 조건도 그대로 만족한다. 가우시안 과정이라 질의를 더해도 기존 질의들의
  결합 분포가 바뀌지 않는다(학습의 실제 측정 시각과 생성의 격자에서 같은 짝의 noise 상관이 같다).
  변수 사이 상관(cfg.fm_noise_cross)을 켜면 linear model of coregionalization을 쓴다: 변수마다 자기
  시간 커널 K_w를 갖는 독립 GP를 두고, 같은 시각의 변수 간 상관 행렬 R의 대칭 제곱근 M = R^½로 섞는다.
  Σ_kj = Σ_w M[v_k, w]·M[v_j, w]·K_w(t_k − t_j). 같은 시각의 변수 간 상관은 정확히 R이고, 같은 변수 안의
  상관은 M이 대각 위주이므로 대체로 자기 커널 K_v를 따른다. 대각 1(M의 행 노름 = 1), 양의 준정부호(양의 준정부호
  행렬들의 합), 주변화 일관성이 유지되고, M = I이면 변수 간 상관이 없는 위의 GP와 같다.
- 사전 중심 μ(cfg.fm_prior = "locf"): X_1 − μ 공간에서 배우고 생성 뒤 μ를 더한다. 이는 원천을 μ만큼 옮긴
  X_0 ~ N(μ, Σ)를 쓰는 것과 같다: τ·(X_1 − μ) + (1 − τ)·Z + μ = τ·X_1 + (1 − τ)·(μ + Z)이고 목표 속도도
  (X_1 − μ) − Z = X_1 − (μ + Z)로 같다. μ는 이력에서만 정해지므로 h가 주어졌을 때 X_0는 여전히 X_1과 독립이다
  (원천이 조건에 따라 달라지는 결합, §4.9 식 4.80과 비교).

흐름 모델은 순간 변수 변환(§3.6 식 3.31)과 Hutchinson trace 추정(식 3.32–3.33)으로 로그우도를 낼 수 있지만, ODE를
τ = 1 → 0으로 거꾸로 적분해야 해(식 3.34–3.35) 이 구현에는 넣지 않았다. 그래서 학습·epoch 선택의 "흐름 NLL"
자리에는 CFM 손실(−½·제곱 오차 합, 로그우도가 아니다)을 둔다. 모델 비교는 표본 기반 지표(격자 상태 Brier, event,
CRPS)로 한다.

ForecastModel(models/model.py)에는 FMGenerator(맨 아래)가 cfg.generator = "fm"으로 등록되어 붙는다. 속도장
네트워크, 원천 분포 p(base noise), 사전 중심 μ(fm_prior), 적분 설정을 이것이 모두 갖고, NF generator ProFITiFlow(models/nf.py)와
같은 인터페이스(models/generator.py의 ContinuousGenerator)를 낸다.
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


class VelocityField(nn.Module):
    """u^θ_τ(X_τ | h): 질의 집합 [N, Q] → 속도 [N, Q](attn 구조)."""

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

    def forward(self, y: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """y = X_τ [N, Q], tau = τ [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → u^θ_τ [N, Q](mask 밖은 0)."""
        x = h + self.y_in(y.unsqueeze(-1)) + self.tau(tau).unsqueeze(1)
        x = self.layers(x, src_key_padding_mask=_safe_padding_mask(mask))
        v = self.out(x).squeeze(-1)
        return torch.where(mask, v, torch.zeros_like(v))


class MixVelocityField(nn.Module):
    """u^θ_τ(X_τ | h)_k = g(X_τ,k, τ, h_k) + c(h_k, τ) · Σ_{j≠k} α_kj(h, τ) · (X_τ,j − τ·m(h_j)).

    - g: pointwise 잔차 MLP(fm_layers개 블록). 자기 질의만 보므로 측정 패턴을 보지 않는다. 분포의 중심을 정한다.
    - m: 평균 head. h_j만 보고 m(h_j) ≈ E[X_1,j | h_j]를 회귀로 배운다(aux_loss, 명제 1 식 4.25–4.26). τ·m(h_j)는
      E[X_τ,j | h]의 추정이다(E[X_0] = 0). mixing 안에서는 gradient를 끊는다.
    - α: SITA처럼 tanh 점수를 행마다 1 + Σ|점수|로 나눠 Σ_j |α_kj| < 1로 묶은 mixing 계수. 다른 질의의 존재는
      여기에만 들어간다. 정규분포 목표의 주변 속도 u_τ(x) = (E[X_1 | X_τ = x] − x)/(1 − τ)(식 4.56)는 x에 대해
      아핀이므로, 선형 mixing으로 상관을 표현할 수 있다.
    - c: 질의별 mixing 세기(h_k, τ의 선형 head).
    출력 head(g의 마지막 층과 c)는 0으로 초기화해 학습 시작 때 속도가 0이다(생성이 항등).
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
        for lin in (self.out[1], self.mix_gain):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def mean_of(self, h: torch.Tensor) -> torch.Tensor:
        """m(h_k) ≈ E[X_1,k | h_k]: 질의별 조건부 평균 [N, Q]. h_k만 본다."""
        return self.mean(h).squeeze(-1)

    def aux_loss(self, y: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """평균 head의 사례별 제곱 오차 합 Σ_k (m(h_k) − X_1,k)² [N](연속 질의만). 조건부 매칭 손실(식 4.62)에서
        f = X_1로 둔 것이고, 최소점이 E[X_1 | h]다(정리 7 식 4.64)."""
        err = (self.mean_of(h) - y) ** 2
        return torch.where(mask, err, torch.zeros_like(err)).sum(-1)

    def forward(self, y: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """y = X_τ [N, Q], tau = τ [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → u^θ_τ [N, Q](mask 밖은 0)."""
        te = self.tau(tau).unsqueeze(1)  # [N, 1, d]
        x = h + self.y_in(y.unsqueeze(-1)) + te
        for blk in self.blocks:
            x = x + blk(x)
        g = self.out(x).squeeze(-1)  # pointwise: 자기 질의만 본다
        hc = h + te
        w = torch.tanh(self.q(hc) @ self.k(hc).transpose(1, 2) * self.scale)  # [N, Q, Q]
        Q = h.shape[1]
        off_diag = ~torch.eye(Q, dtype=torch.bool, device=h.device)
        pair = mask[:, :, None] & mask[:, None, :] & off_diag
        w = torch.where(pair, w, torch.zeros_like(w))
        alpha = w / (1.0 + w.abs().sum(-1, keepdim=True))  # Σ_j |α_kj| < 1
        r = y - tau[:, None] * self.mean_of(h).detach()  # 잔차 r_j = X_τ,j − τ·m(h_j) ≈ X_τ,j − E[X_τ,j | h]
        r = torch.where(mask, r, torch.zeros_like(r))
        mix = (alpha @ r.unsqueeze(-1)).squeeze(-1)
        v = g + self.mix_gain(hc).squeeze(-1) * mix
        return torch.where(mask, v, torch.zeros_like(v))


GP_JITTER = 1e-3  # Σ = (1 − δ)·K + δ·I: 같은 시각 중복 질의에서도 Cholesky가 되게 한다(대각은 1 그대로)


def gp_covariance(time: torch.Tensor, var: torch.Tensor, mask: torch.Tensor, rho: torch.Tensor,
                  ell: torch.Tensor, nugget: torch.Tensor | None = None, jitter: float = GP_JITTER,
                  mix: torch.Tensor | None = None) -> torch.Tensor:
    """상관 원천 분포 p = N(0, Σ)의 공분산 Σ [N, Q, Q](fm_noise = "gp", 모듈 설명 참고).

    time [N, Q](h), var [N, Q](변수 번호), mask [N, Q](True = 흐름 질의), rho·ell [V](변수별 공통 성분 비율, AR(1)
    시간 척도 h), nugget [V](η_v, None이면 0). 같은 변수의 서로 다른 흐름 질의끼리
    K = (1 − η_v)·[ρ_v + (1 − ρ_v)·exp(−|Δt|/ℓ_v)], 대각 1, 그 밖의 짝은 0, mask 밖 질의는 단위 행렬 행이다.
    반환 Σ = (1 − δ)·K + δ·I(대각 1). K는 (1 − η)·(상수 커널 + 지수 커널) + η·I라 양의 준정부호다.
    mix [V, V](M = R^½, 행 노름 1)를 주면 흐름 질의의 모든 짝에 대해 K = Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)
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


def coregionalization_mix(R: torch.Tensor) -> torch.Tensor:
    """변수 간 상관 행렬 R(대각 1, 대칭 양의 준정부호) → 대칭 제곱근 M = R^½. M Mᵀ = R이라 M의 행 norm은 1이다."""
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


def cfm_loss(field: nn.Module, y: torch.Tensor, h: torch.Tensor, mask: torch.Tensor,
             generator: torch.Generator | None = None, noise=None) -> torch.Tensor:
    """각 사례별 conditional flow matching(CFM) 손실을 계산한다. (식 2.9, 조건부 형태 식 4.86)
    −½·CFM 손실: −½·Σ_k (u^θ_τ(X_τ | h)_k − (X_1,k − X_0,k))² 를 계산한다.
    OT·Gauss CFM 손실(식 2.9; 조건부 형태 식 4.86)의 사례별 Monte Carlo 추정이다(τ·X_0를 사례마다 하나씩 뽑는다).
    ([상목] 기대값을 정확히 구하기 어려워 무작위로 다수를 뽑아 평균을 내 기대값을 대신한다.
    )
      y = X_1: [N, Q] 연속 질의, h: [N, Q, d] 조건, mask: [N, Q] bool(연속 질의), generator: 난수 생성기,
      noise: 독립 표준 정규 ε [N, Q] → X_0 ~ p로 바꾸는 함수(상관 원천 p = N(0, Σ), fm_noise = "gp"). None이면
    p = N(0, I). field가 aux_loss를 가지면(MixVelocityField) 평균 head의 제곱 오차(식 4.62)도 같은 −½배로 더한다.
    """
    N = y.shape[0]
    # [상목] 1. τ ~ U[0, 1]을 사례마다 하나씩 뽑는다. 
    tau = torch.rand(N, generator=generator).to(y.device, y.dtype) # τ ~ U[0, 1]
    # [상목] 2. 독립 표준 정규 ε ~ N(0, I) [N, Q]를 사례마다 하나씩 뽑는다.
    z = torch.randn(y.shape, generator=generator).to(y.device, y.dtype) # ε ~ N(0, I)
    if noise is not None: z = noise(z)  # X_0 ~ N(0, Σ): Σ는 질의 시각·변수로만 정해진다(X_1과 독립, 식 4.3의 독립 결합)
    # [상목] 3. X_τ = τ·X_1 + (1 − τ)·X_0(식 2.3, §4.7 식 4.48)를 계산한다.
    y0 = torch.where(mask, y, torch.zeros_like(y)) # X_1. padding 질의는 0으로 두어 항등 변환이 되게 한다
    yt = (1 - tau[:, None]) * z + tau[:, None] * y0 # X_τ = τ·X_1 + (1 − τ)·X_0 (식 2.3)
    # [상목] 4. u^θ_τ(X_τ | h) = field(X_τ, τ, h, mask)를 계산한다.
    v = field(torch.where(mask, yt, torch.zeros_like(yt)), tau, h, mask) # u^θ_τ(X_τ | h)
    # [상목] 5. 목표 속도 X_1 − X_0(식 2.9, §4.7 식 4.33)를 계산한다.
    # [상목] 6. 제곱 오차를 계산한다. err = (u^θ_τ(X_τ | h) − (X_1 − X_0))²
    err = torch.where(mask, (v - (y0 - z)) ** 2, torch.zeros_like(v)) # 목표 속도 X_1 − X_0(식 2.9). 연속 질의만
    # [상목] 7. 사례별 제곱 오차 합 Σ_k err_k을 계산한다.
    total = err.sum(-1)
    # [상목] 8. field가 aux_loss를 가지면(MixVelocityField) 평균 head의 제곱 오차(식 4.62)도 같은 −½배로 더한다.
    if hasattr(field, "aux_loss"):
        total = total + field.aux_loss(y0, h, mask)
    # [상목] 9. 사례별 제곱 오차 합을 −½배로 바꾼 것이 사례별 CFM 손실이다. L_CFM(θ) = E_{τ, X_0, X_1} ‖u^θ_τ(X_τ | h) − (X_1 − X_0)‖²(연속 질의 성분만 합한다).
    return -0.5 * total


@torch.no_grad()
def integrate(field: nn.Module, z: torch.Tensor, h: torch.Tensor, mask: torch.Tensor, steps: int = 16,
              h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
    """흐름 ODE d/dτ ψ_τ = u^θ_τ(ψ_τ | h)(식 3.19)를 ψ_0 = X_0(= z)에서 τ = 0 → 1로 중점법 적분해 X_1을 낸다.
    중점법(§3.4.2, Code 1의 step·Code 2): X_{τ+Δ} = X_τ + Δ·u^θ_{τ+Δ/2}(X_τ + (Δ/2)·u^θ_τ(X_τ)), Δ = 1/steps.
    h_null을 주면 classifier-free guidance: ũ = (1 − w)·u^θ(· | ∅) + w·u^θ(· | c)(식 4.93)."""
    def vel(y, tau):
        t = torch.full((y.shape[0],), tau, device=y.device, dtype=y.dtype)
        v = field(y, t, h, mask)  # u^θ_τ(x | H, c)
        if h_null is not None and w != 1.0:
            v0 = field(y, t, h_null, mask)  # u^θ_τ(x | H, ∅)
            v = v0 + w * (v - v0)  # = (1 − w)·v0 + w·v (식 4.93)
        return v

    y = torch.where(mask, z, torch.zeros_like(z))
    dt = 1.0 / steps
    for k in range(steps):
        tau = k * dt
        mid = y + 0.5 * dt * vel(y, tau)  # X_τ + (Δ/2)·u^θ_τ(X_τ)
        y = y + dt * vel(mid, tau + 0.5 * dt)  # X_{τ+Δ} = X_τ + Δ·u^θ_{τ+Δ/2}(mid)
    return torch.where(mask, y, torch.zeros_like(y))


@register("fm") # 이 클래스는 "fm"으로 ForecastModel에 등록된다.
class FMGenerator(ContinuousGenerator):
    """Flow Matching generator: velocity 네트워크(field) + base noise(cfg.fm_noise) + 사전 중심 μ(cfg.fm_prior) + 적분 단계 수.

    ContinuousGenerator 인터페이스(ProFITiFlow와 같음)를 낸다. time·var [N, Q]는 정렬된 질의의 시각·변수,
    anchor [N, V_out, 3]는 출력 변수별 [마지막 정규화 값, log1p(경과 h), 관측 여부]다.
    - loss: 사례별 −½·CFM 손실 [N](식 2.9, NF의 로그밀도 자리).
    - decode: 원천 X_0 ~ p → ODE 적분 → X_1 [N, Q]. h_null을 주면 classifier-free guidance(세기 w, 식 4.93).
    - guidance_log_ratio: None. FM은 속도 결합(식 4.93)으로 guidance하므로 재표집에 쓸 밀도 비가 없다.
    μ를 빼고 더하는 일과 독립 표준 정규 ε → 원천 X_0 ~ p 변환이 모두 이 안에 있어, 학습과 생성이 같은 공간(X_1 − μ)과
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

    def prior_mean(self, anchor: torch.Tensor | None, var: torch.Tensor) -> torch.Tensor | None:
        """사전 중심 μ [N, Q](fm_prior = "locf"): 질의 변수의 마지막 정규화 관측값, 관측이 없으면 0. "none"이면 None.
        X_1 − μ 공간에서 배우는 것은 원천을 X_0 ~ N(μ, Σ)로 옮기는 것과 같다(모듈 설명). μ는 이력에서만 정해지므로
        classifier-free guidance의 무조건 쪽(∅)에도 같은 μ를 쓴다."""
        if self.prior == "none":
            return None
        idx = var.clamp(0, anchor.shape[1] - 1).unsqueeze(-1).expand(-1, -1, anchor.shape[-1])
        a = torch.gather(anchor, 1, idx)  # [N, Q, 3]
        return a[..., 0] * a[..., 2]

    def base_noise(self, eps: torch.Tensor, time: torch.Tensor | None, var: torch.Tensor | None,
                   fmask: torch.Tensor) -> torch.Tensor:
        """독립 표준 정규 ε [N, Q] → 원천 X_0 ~ p. "iid"면 p = N(0, I)(ε 그대로), "gp"면 질의 시각·변수로 정한
        p = N(0, Σ)."""
        if self.noise_kind == "iid":
            return eps
        if time is None or var is None:
            raise ValueError("fm_noise = 'gp'에는 질의 시각·변수(time, var)가 필요하다.")
        return correlated_noise(eps, time, var, fmask, self.rho, self.ell, self.nugget, self.mix)

    def loss(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
             var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
             generator: torch.Generator | None = None) -> torch.Tensor:
        """사례별 −½·CFM 손실 [N] (식 2.9). 
        X_1 − μ 공간에서 배운다. generator를 주면 τ·X_0를 그것으로 뽑는다(검증 손실 고정)."""
        mu = self.prior_mean(anchor, var)
        return cfm_loss(self.field, y if mu is None else y - mu, h, fmask, generator,
                        lambda eps: self.base_noise(eps, time, var, fmask))

    def decode(self, z: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
               var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
               h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
        """독립 표준 정규 ε(인자 z) [N, Q] → 원천 X_0 ~ p → 흐름 ODE 적분(X_1 − μ 공간, 식 3.19) → μ를 더한
        X_1 [N, Q]."""
        y = integrate(self.field, self.base_noise(z, time, var, fmask), h, fmask, self.steps, h_null, w)
        mu = self.prior_mean(anchor, var)
        return y if mu is None else y + torch.where(fmask, mu, torch.zeros_like(mu))

    def residuals(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, var: torch.Tensor,
                  anchor: torch.Tensor | None = None) -> torch.Tensor:
        """mix 구조의 조건부 잔차 e = (X_1 − μ) − m(h) ≈ (X_1 − μ) − E[X_1 − μ | h] [N, Q](fmask 밖은 NaN).
        상관 원천 p = N(0, Σ)의 모수 추정용(fit_fm_noise.py)."""
        if not hasattr(self.field, "mean_of"):
            raise ValueError("잔차에는 FM mix 구조(fm_arch = 'mix')가 필요하다.")
        mu = self.prior_mean(anchor, var)
        e = (y if mu is None else y - mu) - self.field.mean_of(h)
        return torch.where(fmask, e, torch.full_like(e, float("nan")))
