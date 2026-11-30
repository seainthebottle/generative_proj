"""Normalizing Flow Generator: Conditional Triangular Normalizing Flow(project_plan.md 5.2의 1단계).

출처: Yalavarthy et al., "Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows" (ProFITi). 
질의 집합 Y = {(t_k, c_k, y_k)}의 공동 분포 p(Y | H)를, 질의별 조건 h_k로 매개한 가역 변환 z = f(y; h)와 표준정규 기저 분포로 표현한다.

[상목] Flow는 다음 세 구성요소로 이루어지며, 이 파일도 같은 순서의 구획으로 나뉜다.
한 블록 = [1] Conditional affine --> [2] SITA --> [3] Shiesh. 블록을 cfg.n_flow_blocks개 쌓고, 마지막에 Conditional affine을 하나 더 둔다(ConditionalTriangularFlow).
[1] Conditional affine(논문 식 14의 EL): z_k = y_k · exp(s(h_k)) + t(h_k). 원소별로 늘이고 옮긴다.
[2] SITA(sorted invertible triangular attention, 식 8–10): z = A y. A는 h로만 만든 하삼각 행렬이고 대각은 양수라
  가역이며 log|det| = Σ log A_kk. 질의를 (시각, 변수 ID) 순으로 정렬해 삼각 구조의 순서를 고정한다.
  비대각은 tanh 점수를 행마다 1 + Σ|점수|로 나누고 ρ·A_kk를 곱해 행 대각 우세(Σ_j |A_kj| < ρ·A_kk)로
  만든다. 그래서 생성 때의 삼각 풀이 증폭이 1/(1−ρ)로 묶이고, 학습(Q ≤ 256)보다 긴 질의 집합에서도
  역변환이 폭주하지 않는다(원 논문에서 바꾼 부분). 예전의 "행 위치의 제곱근으로 나누기"는 Q ≈ 900에서
  샘플이 1e16까지 커졌다.
[3] Shiesh(식 12–13): v = asinh(e^b · sinh(b·u)) / b. 원소별 가역 활성화이며 |u|가 크면 기울기가 1로 수렴해
  값의 범위를 제한하지 않는다. b = 1로 고정한다.

padding 질의는 모든 층에서 항등으로 두고, 기저 로그밀도와 log|det|에서 뺀다.
ForecastModel(models/model.py)에는 ProFITiFlow(맨 아래)가 cfg.generator = "nf"로 등록되어 붙는다
(models/generator.py의 공통 인터페이스). FM generator(models/fm.py)와 같은 골격을 공유한다.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .generator import ContinuousGenerator, register

# ============================================================================================================
# 공통: 상수와 도움 함수
# ============================================================================================================

_LOG_2PI = math.log(2 * math.pi)


def _masked(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """padding 질의(mask = False) 자리를 0으로 만든다."""
    return torch.where(mask, x, torch.zeros_like(x))


# ============================================================================================================
# [1] Conditional affine (논문 식 14의 EL): 조건에 따라 각 값을 원소별로 늘이고 옮긴다
# ============================================================================================================

class ConditionalAffine(nn.Module):
    """Conditional affine(elementwise linear transformation): z_k = y_k · exp(s(h_k)) + t(h_k).

    [상목] 이 층의 존재 의의:
      SITA와 Shiesh는 분포의 중심을 옮기지 못하므로, 이 층이 질의별 조건 h_k에 따라 scale과 shift를 준다.
    - Log-scale s는 max_log_scale · tanh(· / max_log_scale)로 [−max_log_scale, max_log_scale]에 묶어 scale이 항상 양수이고 유계가 되게 한다. 그래서 역변환이 항상 존재한다.
    - 원소별 변환이라 Jacobian이 대각이고, log|det| = Σ_k s_k이다.
    - 마지막 층의 가중치를 0으로 초기화해 학습 시작 때는 항등 변환(s = 0, t = 0)이다.
    - Padding 질의는 s = t = 0이라 항등이다.
    """
    def __init__(self, d_model: int, max_log_scale: float = 3.0):
        super().__init__()
        self.max_log_scale = max_log_scale
        self.net = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """조건 h [B, Q, d] → (log-scale s, shift t), 각각 [B, Q]."""
        raw = self.net(h)
        m = self.max_log_scale
        return m * torch.tanh(raw[..., 0] / m), raw[..., 1]

    def forward(self, y, h, mask):
        """data --> latent (학습): z = y · exp(s) + t와 log|det| = Σ s_k."""
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return y * torch.exp(s) + t, s.sum(-1)

    def inverse(self, z, h, mask):
        """latent --> data (생성): y = (z − t) · exp(−s)."""
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return (z - t) * torch.exp(-s)


# ============================================================================================================
# [2] SITA (논문 식 8–10): 정렬된 질의 위의 하삼각 attention으로 질의 사이의 상관관계를 표현한다
# ============================================================================================================

class SITA(nn.Module):
    """SITA(sorted invertible triangular attention): 질의 사이의 상관관계를 표현하는 선형 flow 층.
    질의 Q개의 값 y ∈ R^Q를 하삼각 행렬 A로 z = A y로 바꾼다. 
    [상목] 이 층의 존재의의:
      각 z_i는 자기 값 y_i와 앞선 질의 값 y_j(j < i)의 가중합이므로, 이 층이 질의 사이의 상관관계를 담당한다.
      (Shiesh·affine은 원소별 함수라 변수간의 상관관계를 만들지 못한다)

    [상목 정리] 설계와 그 이유:
    - A는 조건 h로만 만들고 y는 보지 않는다. 그래야 변환이 y에 대해 선형이라 역변환이 A의 역행렬 하나로 정해진다.
    - A는 하삼각이고 대각 A_ii = softplus(·) + eps > 0이다. 그래서 다음의 좋은 성질이 있다.
        · Diagonal이 모두 양수여서 det A가 0이 되지 않아 가역이다. log|det A| = Σ_i log A_ii로 O(Q)에 계산된다(forward가 돌려주는 logdet).
        · 역변환은 전진 대입(solve_triangular)으로 O(Q²)에 저렴한 비용으로 계산된다. dense 행렬이면 O(Q³)이다.
    - 하삼각 구조는 질의 순서에 의존하므로, 순서를 바꾸면 결과가 달라져 permutation invariance가 깨진다.
      그래서 이 층에 들어오기 전에 ForecastModel._sort_order(models/model.py)가 질의를 (시각, 변수 ID) 순으로 정렬해 순서를 고정한다.
      이 클래스는 정렬된 입력을 가정한다.
    - padding 질의는 대각 1, 비대각 0으로 두어 항등 변환이 되게 하고, logdet에서도 뺀다.

    비대각의 크기 제한(norm = "row", 기본값, 원 논문에서 바꾼 부분):
    - 비대각 점수 w_ij = tanh(q_i · k_j / √d)를 행마다 S_i = Σ_j |w_ij|로 정규화해
        A_ij = ρ · A_ii · w_ij / (1 + S_i)   (j < i)
      로 둔다. 그러면 Σ_j |A_ij| = ρ · A_ii · S_i / (1 + S_i) < ρ · A_ii, 즉 행 대각 우세가 질의 수와 무관하게 성립한다.
    - A = D + N(D = diag(A), N = 비대각)으로 쓰면 D⁻¹A = I + D⁻¹N이고 ‖D⁻¹N‖_∞ < ρ < 1이다. 따라서
      ‖(D⁻¹A)⁻¹‖_∞ ≤ 1/(1 − ρ)이므로, 생성 때 역변환이 값을 키우는 정도가 Q와 무관하게 1/(1 − ρ)로 묶인다.
      학습(Q ≤ 256)보다 훨씬 긴 격자 질의(Q = 336 이상)로 생성해도 표본이 발산하지 않는 이유다.
    - norm = "sqrt"는 이 제약을 넣기 전의 방식으로, 비대각을 행 위치의 제곱근 √i로 나눈다. 행 합이 √i 정도로
      자라 대각 우세가 보장되지 않으므로 긴 질의에서 역변환이 폭주했다(Q ≈ 900에서 표본이 1e16까지 커짐).
      sita_norm이 없는 예전 체크포인트를 읽을 때만 쓴다(config.ModelConfig).
    """
    def __init__(self, d_model: int, d_attn: int, eps: float = 1e-3, norm: str = "row", rho: float = 0.9):
        super().__init__()
        if norm not in ("row", "sqrt"):
            raise ValueError(norm)
        if not 0.0 < rho < 1.0:
            raise ValueError(f"sita_rho는 (0, 1) 안이어야 합니다: {rho}")
        self.q = nn.Linear(d_model, d_attn)
        self.k = nn.Linear(d_model, d_attn)
        self.diag = nn.Linear(d_model, 1)
        self.eps = eps
        self.norm = norm
        self.rho = rho
        self.scale = 1.0 / math.sqrt(d_attn)
        # 초기에는 항등에 가깝게: softplus(log(e-1)) = 1
        nn.init.zeros_(self.diag.weight)
        nn.init.constant_(self.diag.bias, math.log(math.e - 1))

    def matrix(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """조건 h [B, Q, d]로 lower triangular matrix A [B, Q, Q]와 그 diagonal [B, Q]을 만든다."""
        Q = h.shape[1]
        scores = torch.tanh(self.q(h) @ self.k(h).transpose(1, 2) * self.scale)
        idx = torch.arange(Q, device=h.device) 
        strict_lower = idx[:, None] > idx[None, :] 
        pair = mask[:, :, None] & mask[:, None, :] & strict_lower # Q×Q 마스크를 만들고 엄격한 하삼각 부분만 남긴다(padding 질의가 낀 쌍은 제외한다)
        diag = F.softplus(self.diag(h).squeeze(-1)) + self.eps # 대각은 softplus에 통과시켜 무조건 양수를 만든다. 그러면 A가 가역행렬이 된다. eps는 0에 가까운 작은 값으로, logdet 계산에서 log(0) 방지용이다.
        diag = torch.where(mask, diag, torch.ones_like(diag)) # padding 질의는 대각 1, 비대각 0으로 두어 항등 변환이 되게 한다
        w = torch.where(pair, scores, torch.zeros_like(scores))
        # 비대각의 크기 제한(norm = "row", 기본값, 원 논문에서 바꾼 부분):
        if self.norm == "row":
            off = self.rho * diag[..., None] * w / (1.0 + w.abs().sum(-1, keepdim=True))
        else:
            off = w * torch.rsqrt(idx.clamp(min=1).to(h.dtype))[None, :, None]
        return off + torch.diag_embed(diag), diag

    def forward(self, y, h, mask):
        """data --> latent (학습): z = A y와 log|det A| = Σ log A_ii(padding 제외)."""
        A, diag = self.matrix(h, mask)
        z = (A @ y.unsqueeze(-1)).squeeze(-1)
        return z, _masked(torch.log(diag), mask).sum(-1)

    def inverse(self, z, h, mask):
        """latent --> data (생성): A y = z를 전진 대입으로 푼다."""
        A, _ = self.matrix(h, mask)
        return torch.linalg.solve_triangular(A, z.unsqueeze(-1), upper=False).squeeze(-1)


# ============================================================================================================
# [3] Shiesh (논문 식 12–13): 원소별 invertible activation으로 분포를 비선형으로 휘게 한다
# ============================================================================================================

_SHIESH_THRESHOLD = 20.0  # |x|가 이보다 크면 overflow를 피해 근사식을 쓴다(_shiesh_core 참고)

def _shiesh_core(x: torch.Tensor, c: float) -> torch.Tensor:
    """[상목] Normalizing Flow를 사용하는 ProFiTi의 특성상 activation function은 다음 조건을 만족해야 한다.
      - diffeomorphism (역함수를 사용하므로)
      - f'(x) <> 0 (그래야 log|det ∂z/∂y|가 정의됨)
      - 정의역과 치역이 모두 실수 전체 범위
      - 비선형 (표현력 증대)
    이를 만족하도록 설계된 함수가 Shiesh이다(논문 식 12):
         Shiesh(u; b) = (1/b)·asinh(e^b · sinh(b·u)).
    이 함수는 그 핵심인 g(x; c) = asinh(e^c · sinh(x))를 계산한다. Shiesh 클래스는 x = b·u, c = b로 부른 뒤
    b로 나누며, 이 코드에서 b = 1로 고정되어 있으므로 Shiesh(u) = asinh(e · sinh(u))이다. g는 다음 성질을 가진다:
    - 역함수: g⁻¹(x; c) = asinh(e^-c · sinh(x)) = g(x; -c). 그래서 Shiesh.inverse는 같은 함수에 c = -b를 넣는다.
    - |x|가 작으면 g(x; c) ≈ e^c · sinh(x)이고, |x|가 크면 g(x; c) ≈ sign(x)·(|x| + c)이다.
    - |x| > _SHIESH_THRESHOLD이면 sinh가 overflow해 엉뚱한 결과가 나오지 않도록 정확한 식 대신 sign(x)·(|x| + c)를 쓴다."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD) # |x|가 큰 경우 overflow를 막기 위해 제한
    exact = torch.asinh(math.exp(c) * torch.sinh(xc))
    approx = torch.sign(x) * (x.abs() + c)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, approx)


def _shiesh_log_derivative(x: torch.Tensor, c: float) -> torch.Tensor:
    """g(x; c) = asinh(e^c · sinh(x))의 로그 미분(flow의 log|det|에 들어간다).
       g'(x) = e^c · cosh(x) / sqrt(1 + e^(2c) · sinh²(x))이므로
       log g'(x) = c + log(cosh(x)) − 0.5·log(1 + e^(2c) · sinh²(x)).
    |x| > _SHIESH_THRESHOLD에서는 g'(x) → 1이므로 0을 돌려준다(_shiesh_core의 근사 구간과 같다)."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD)
    exact = c + torch.log(torch.cosh(xc)) - 0.5 * torch.log1p(math.exp(2 * c) * torch.sinh(xc) ** 2)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, torch.zeros_like(x))


class Shiesh(nn.Module):
    """
    Shiesh 함수를 이용한 forward와 inverse를 구현한 클래스
    [상목] 이 층의 존재의의:
      다른 두 층은 선형변환으로 비선형 표현력이 부족하다. Shiesh는 원소별 비선형 변환으로 분포를 휘게 한다.
    """
    def __init__(self, b: float = 1.0):
        super().__init__()
        self.b = b

    def forward(self, u, h, mask):
        """ data  --> latent (학습)"""
        b = self.b
        v = _shiesh_core(b * u, b) / b
        # [저자] logdet은 NF에서 change of variables 공식으로 log|det ∂z/∂y|에 들어간다. Shiesh는 원소별로 계산하므로 logdet = Σ log g'(u_k; b)이다.
        logdet = _masked(_shiesh_log_derivative(b * u, b), mask).sum(-1)
        return torch.where(mask, v, u), logdet # [상목] log determinant도 리턴한다.

    def inverse(self, v, h, mask):
        """ latent --> data (생성)"""
        b = self.b
        u = _shiesh_core(b * v, -b) / b
        return torch.where(mask, u, v)


# ============================================================================================================
# Flow 조립 (논문 식 15): [1] → [2] → [3] 블록을 쌓아 f⁻¹(data → latent)을 만든다
# ============================================================================================================

class ConditionalTriangularFlow(nn.Module):
    """[상목] profiti-block은 [1] ConditionalAffine → [2] SITA → [3] Shiesh를 n_flow_blocks개 쌓고, 마지막에 ConditionalAffine을 하나 더 둔 conditional triangular flow이다.
    - forward는 각 층의 log|det|를 더해 change-of-variables 공식(논문 식 3)에 쓸 전체 log|det ∂z/∂y|를 만든다.
    - inverse는 층을 거꾸로 따라가며 각 층의 inverse를 적용한다.
    논문 식 15의 블록은 Shiesh(EL(SITA(y)))로 SITA가 먼저지만, 이 구현은 affine을 SITA 앞에 둔다. 블록을 쌓으면
    affine → SITA → Shiesh → affine → … 로 세 층이 번갈아 놓이는 점은 같다."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(cfg.n_flow_blocks):
            # [저자] 3개 층을 하나의 블록으로 쌓는다. affine → SITA → Shiesh 순서로 쌓는다.
            # 논문 식 15의 블록은 Shiesh(EL(SITA(y)))로 SITA가 먼저지만, 이 구현은 affine을 SITA 앞에 둔다. 블록을 쌓으면
            # affine → SITA → Shiesh → affine → … 로 세 층이 번갈아 놓이는 점은 같다.
            layers += [
                ConditionalAffine(cfg.d_model),
                SITA(cfg.d_model, cfg.d_attn, norm=cfg.sita_norm, rho=cfg.sita_rho),
                Shiesh(),
            ]
        layers.append(ConditionalAffine(cfg.d_model))
        self.layers = nn.ModuleList(layers)

    def forward(self, y, h, mask):
        """[상목] 데이터 → 잠재 (z, log|det ∂z/∂y|)를 돌려준다."""
        logdet = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        y = _masked(y, mask)
        for layer in self.layers:
            y, ld = layer(y, h, mask)
            logdet = logdet + ld
        return y, logdet

    def inverse(self, z, h, mask):
        """[상목] 잠재 → 데이터"""
        z = _masked(z, mask)
        for layer in reversed(self.layers):
            z = layer.inverse(z, h, mask)
        return z


@register("nf")
class ProFITiFlow(ConditionalTriangularFlow, ContinuousGenerator):
    """NF 연속값 generator. ConditionalTriangularFlow에 ContinuousGenerator 인터페이스(FMGenerator와 같음)를 붙인다.
    상속이라 매개변수 이름(flow.layers.*)은 예전 체크포인트와 같다. time·var·anchor·generator는 쓰지 않는다.
    - loss: 연속 질의의 정확한 로그 밀도(논문 식 3) [N].
    - decode: 역변환. classifier-free guidance는 decode가 아니라 guidance_log_ratio의 밀도 비로
      재표집해서 한다(guidance/sampler.py의 CFGSampler).
    """

    def __init__(self, cfg: ModelConfig):
        if getattr(cfg, "fm_prior", "none") != "none":
            raise ValueError("fm_prior는 FM generator(generator = 'fm')에서만 쓴다.")
        if getattr(cfg, "fm_noise", "iid") != "iid":
            raise ValueError("fm_noise = 'gp'는 FM generator(generator = 'fm')에서만 쓴다.")
        super().__init__(cfg)

    def log_density(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor) -> torch.Tensor:
        """log p(y | h) = Σ_k log N(z_k; 0, 1) + log|det ∂z/∂y| [N](fmask 밖 제외)."""
        z, logdet = self(y, h, fmask)
        return _masked(-0.5 * (z**2 + _LOG_2PI), fmask).sum(-1) + logdet

    def loss(self, y, h, fmask, *, time=None, var=None, anchor=None, generator=None) -> torch.Tensor:
        return self.log_density(y, h, fmask)

    def decode(self, z, h, fmask, *, time=None, var=None, anchor=None, h_null=None, w=1.0) -> torch.Tensor:
        return self.inverse(z, h, fmask)

    def guidance_log_ratio(self, y, h, h_null, fmask) -> torch.Tensor:
        """log p(y | H, c) − log p(y | H, ∅) [N]. CFGSampler가 [·]^(w−1)로 재표집해 p(y|H,c)^w p(y|H)^(1−w)에서 뽑는다."""
        return self.log_density(y, h, fmask) - self.log_density(y, h_null, fmask)
