"""ProFITi: 조건부 삼각 정규화 흐름(project_plan.md 5.2의 1단계).

출처: Yalavarthy et al., "Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows" (ProFITi). 
질의 집합 Y = {(t_k, c_k, y_k)}의 공동 분포 p(Y | H)를, 질의별 조건 h_k로 매개한 가역 변환 z = f(y; h)와 표준정규 기저 분포로 표현한다.

Flow는 다음 세 구성요소로 이루어지며, 이 파일도 같은 순서의 구획으로 나뉜다.
한 블록 = [1] Conditional affine --> [2] SITA --> [3] Shiesh. 블록을 cfg.n_flow_blocks개 쌓고, 마지막에
Conditional affine을 하나 더 둔다(ConditionalTriangularFlow).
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

discrete_states(models/states.py): support_state·death 질의를 흐름에서 빼고 시간별 6상태 사슬로 낸다.
    log p(Y | H, a) = log p(S | H, a) + log p(Y_연속 | S, H, a)
흐름 조건 h에는 경로가 들어간다(학습은 관측 경로, 생성은 사슬에서 뽑은 경로). 생성할 때 support_state·death
질의 자리에는 뽑은 경로의 ⌈t⌉시 값(정규화 단위)을 넣으므로, 출력 형식은 흐름만 쓰는 모델과 같다.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from .batch import ForecastBatch
from .encoder import ConditionEncoder, ProFITiConfig
from .fm import cfm_loss, correlated_noise, integrate, make_velocity_field
from .states import (DEAD, N_HOURS, N_TX, TX_UNKNOWN, PathConditioner, StateDecoder, StatePathModel, TreatDecoder,
                     carry_alive, hour_index)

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

    SITA와 Shiesh는 분포의 중심을 옮기지 못하므로, 이 층이 질의별 조건 h_k에 따라 scale과 shift를 준다.
    - Log-scale s는 max_log_scale · tanh(· / max_log_scale)로 [−max_log_scale, max_log_scale]에 묶어 scale이
      항상 양수이고 유계가 되게 한다. 그래서 역변환이 항상 존재한다.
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
    각 z_i는 자기 값 y_i와 앞선 질의 값 y_j(j < i)의 가중합이므로, 이 층이 질의 사이의 상관관계를 담당한다.
    (Shiesh·affine은 원소별 함수라 변수간의 상관관계를 만들지 못한다)

    설계와 그 이유:
    - A는 조건 h로만 만들고 y는 보지 않는다. 그래야 변환이 y에 대해 선형이라 역변환이 A의 역행렬 하나로 정해진다.
    - A는 하삼각이고 대각 A_ii = softplus(·) + eps > 0이다. 그래서 다음의 좋은 성질이 있다.
        · Diagonal이 모두 양수여서 det A가 0이 되지 않아 가역이다. log|det A| = Σ_i log A_ii로 O(Q)에 계산된다(forward가 돌려주는 logdet).
        · 역변환은 전진 대입(solve_triangular)으로 O(Q²)에 저렴한 비용으로 계산된다. dense 행렬이면 O(Q³)이다.
    - 하삼각 구조는 질의 순서에 의존하므로, 순서를 바꾸면 결과가 달라져 permutation invariance가 깨진다.
      그래서 이 층에 들어오기 전에 ProFITi._sort_order가 질의를 (시각, 변수 ID) 순으로 정렬해 순서를 고정한다.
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
      sita_norm이 없는 예전 체크포인트를 읽을 때만 쓴다(encoder.ProFITiConfig).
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
    """Normalizing Flow를 사용하는 ProFiTi의 특성상 activation function은 다음 조건을 만족해야 한다.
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
    """Shiesh 함수를 이용한 forward와 inverse를 구현한 클래스"""
    def __init__(self, b: float = 1.0):
        super().__init__()
        self.b = b

    def forward(self, u, h, mask):
        """ data  --> latent (학습)"""
        b = self.b
        v = _shiesh_core(b * u, b) / b
        # logdet은 NF에서 change of variables 공식으로 log|det ∂z/∂y|에 들어간다. Shiesh는 원소별로 계산하므로 logdet = Σ log g'(u_k; b)이다.
        logdet = _masked(_shiesh_log_derivative(b * u, b), mask).sum(-1)
        return torch.where(mask, v, u), logdet

    def inverse(self, v, h, mask):
        """ latent --> data (생성)"""
        b = self.b
        u = _shiesh_core(b * v, -b) / b
        return torch.where(mask, u, v)


# ============================================================================================================
# Flow 조립 (논문 식 15): [1] → [2] → [3] 블록을 쌓아 f⁻¹(data → latent)을 만든다
# ============================================================================================================

class ConditionalTriangularFlow(nn.Module):
    """profiti-block = [1] ConditionalAffine → [2] SITA → [3] Shiesh를 n_flow_blocks개 쌓고, 마지막에
    ConditionalAffine을 하나 더 둔 conditional triangular flow.
    forward는 각 층의 log|det|를 더해 change-of-variables 공식(논문 식 3)에 쓸 전체 log|det ∂z/∂y|를 만든다.
    inverse는 층을 거꾸로 따라가며 각 층의 inverse를 적용한다.
    논문 식 15의 블록은 Shiesh(EL(SITA(y)))로 SITA가 먼저지만, 이 구현은 affine을 SITA 앞에 둔다. 블록을 쌓으면
    affine → SITA → Shiesh → affine → … 로 세 층이 번갈아 놓이는 점은 같다."""
    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(cfg.n_flow_blocks):
            # 3개 층을 하나의 블록으로 쌓는다. affine → SITA → Shiesh 순서로 쌓는다.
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
        """데이터 → 잠재. (z, log|det ∂z/∂y|)를 돌려준다."""
        logdet = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        y = _masked(y, mask)
        for layer in self.layers:
            y, ld = layer(y, h, mask)
            logdet = logdet + ld
        return y, logdet

    def inverse(self, z, h, mask):
        """잠재 → 데이터."""
        z = _masked(z, mask)
        for layer in reversed(self.layers):
            z = layer.inverse(z, h, mask)
        return z


# ============================================================================================================
# 전체 모델: 이력 인코더 + (상태·treatment 사슬) + 연속 생성기(위의 flow 또는 Flow Matching)
# ============================================================================================================

class ProFITi(nn.Module):
    """p(Y | H) (n_strategies = 0) 또는 전략 조건 기준선 p(Y | H, a) (n_strategies = 2)."""

    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ConditionEncoder(cfg)
        gen = getattr(cfg, "generator", "nf")
        if gen not in ("nf", "fm"):
            raise ValueError(f"generator: {gen}")
        # 연속 생성기. 이름은 둘 다 flow로 두어 성분(흐름) 구분·체크포인트 키 규칙을 같게 한다
        self.flow = make_velocity_field(cfg) if gen == "fm" else ConditionalTriangularFlow(cfg)
        prior = getattr(cfg, "fm_prior", "none")
        if prior not in ("none", "locf"):
            raise ValueError(f"fm_prior: {prior}")
        if prior != "none" and gen != "fm":
            raise ValueError("fm_prior는 FM 생성기(generator = 'fm')에서만 쓴다.")
        noise = getattr(cfg, "fm_noise", "iid")
        if noise not in ("iid", "gp"):
            raise ValueError(f"fm_noise: {noise}")
        if noise == "gp":
            if gen != "fm":
                raise ValueError("fm_noise = 'gp'는 FM 생성기(generator = 'fm')에서만 쓴다.")
            rho = torch.as_tensor(cfg.fm_noise_rho, dtype=torch.float32)
            ell = torch.as_tensor(cfg.fm_noise_ell, dtype=torch.float32)
            if rho.shape != (cfg.n_out_vars,) or ell.shape != (cfg.n_out_vars,):
                raise ValueError("fm_noise_rho·fm_noise_ell은 길이 n_out_vars여야 한다.")
            nug = torch.as_tensor(getattr(cfg, "fm_noise_nugget", ()) or (0.0,) * cfg.n_out_vars, dtype=torch.float32)
            if nug.shape != (cfg.n_out_vars,):
                raise ValueError("fm_noise_nugget은 비어 있거나 길이 n_out_vars여야 한다.")
            if (rho < 0).any() or (rho >= 1).any() or (ell <= 0).any() or (nug < 0).any() or (nug >= 1).any():
                raise ValueError("fm_noise_rho·fm_noise_nugget은 [0, 1), fm_noise_ell은 0보다 커야 한다.")
            # cfg에서 다시 만들므로 체크포인트에는 넣지 않는다
            self.register_buffer("fm_rho", rho, persistent=False)
            self.register_buffer("fm_ell", ell, persistent=False)
            self.register_buffer("fm_nug", nug, persistent=False)
            V = cfg.n_out_vars
            cs = float(getattr(cfg, "fm_noise_cross_scale", 0.0))
            cross = getattr(cfg, "fm_noise_cross", ())
            if cs > 0:
                R = torch.as_tensor(cross, dtype=torch.float64)
                if R.numel() != V * V:
                    raise ValueError("fm_noise_cross는 n_out_vars × n_out_vars여야 한다.")
                R = R.reshape(V, V)
                if (not torch.allclose(R, R.T, atol=1e-6) or not torch.allclose(R.diagonal(), torch.ones(V, dtype=R.dtype))
                        or torch.linalg.eigvalsh(R).min() < -1e-6):
                    raise ValueError("fm_noise_cross는 대각 1인 대칭 양의 준정부호 행렬이어야 한다.")
                if not 0 < cs < 1 or float(getattr(cfg, "fm_noise_cross_ell", 1.0)) <= 0:
                    raise ValueError("fm_noise_cross_scale은 (0, 1), fm_noise_cross_ell은 0보다 커야 한다.")
                self.register_buffer("fm_cross", R.float(), persistent=False)
            else:
                self.fm_cross = None
        if getattr(cfg, "cfg_drop", 0.0) > 0:
            if cfg.n_strategies == 0:
                raise ValueError("cfg_drop(classifier-free guidance)은 전략 조건 모델에서만 쓴다.")
            if not (cfg.discrete_states and cfg.state_encoder):
                raise ValueError("cfg_drop에는 전용 상태 인코더(discrete_states, state_encoder)가 필요하다.")
        # classifier-free guidance 세기(생성 때). FM은 속도 결합, NF는 밀도 비를 내고 재표집은
        # guidance/sampler.py의 CFGSampler가 한다
        self.cfg_w = 1.0
        self.last_log_ratio: torch.Tensor | None = None  # NF: 마지막 생성의 log p(Y_연속|H,c) − log p(Y_연속|H,∅) [n, B]
        self.fm_steps = int(getattr(cfg, "fm_steps", 16))
        if cfg.discrete_states:
            if cfg.ss_var < 0 or cfg.death_var < 0:
                raise ValueError("discrete_states에는 ss_var·death_var(출력 변수 번호)가 필요합니다.")
            if cfg.path_arch not in ("ctx", "decoder"):
                raise ValueError(f"path_arch: {cfg.path_arch}")
            self.states = StateDecoder(cfg) if cfg.path_arch == "decoder" else StatePathModel(cfg)
            self.path_cond = PathConditioner(cfg)
            self.state_encoder = ConditionEncoder(cfg) if cfg.state_encoder else None
            if cfg.abrupt_cond and cfg.path_arch != "decoder":
                raise ValueError("abrupt_cond에는 path_arch='decoder'가 필요합니다.")
            if getattr(cfg, "abrupt_film", False) and not cfg.abrupt_cond:
                raise ValueError("abrupt_film에는 abrupt_cond가 필요합니다.")
            if getattr(cfg, "treat_chain", False):
                if cfg.path_arch != "decoder":
                    raise ValueError("treat_chain에는 path_arch='decoder'가 필요합니다.")
                self.treats = TreatDecoder(cfg)
                self.treat_cond = nn.Embedding(N_TX + 1, cfg.d_model)  # 질의 시각의 처치 → 흐름 조건(흐름 성분)
                nn.init.zeros_(self.treat_cond.weight)
            else:
                self.treats = self.treat_cond = None
        else:
            self.states = self.path_cond = self.state_encoder = None
            self.treats = self.treat_cond = None
            if getattr(cfg, "treat_chain", False):
                raise ValueError("treat_chain에는 discrete_states가 필요합니다.")
            if cfg.abrupt_cond:
                raise ValueError("abrupt_cond에는 discrete_states가 필요합니다.")
        # 생성에서 급변 점수를 어디서 가져오는가: "predict"(예측 분포에서 뽑음, 기본) | "actual"(batch.abrupt, 점검용)
        self.abrupt_mode = "predict"
        self.last_abrupt: torch.Tensor | None = None  # 마지막 생성에 쓴 급변 점수 [n, B]
        self.last_treat: torch.Tensor | None = None  # 마지막 생성의 처치 경로 [n, B, 24](처치 사슬 모델)
        self.last_path: torch.Tensor | None = None  # 마지막 생성의 상태 경로 [n, B, 24]
        self.fixed_treat: torch.Tensor | None = None  # [B, 24] 주면 처치를 지정해 생성(−1 자유)

    # ----- 성분(상태 사슬 / 흐름) -----
    @property
    def separate_components(self) -> bool:
        """사슬과 흐름이 매개변수를 공유하지 않는가(전용 인코더). 그러면 성분별로 epoch를 고를 수 있다."""
        return bool(self.cfg.discrete_states and self.cfg.state_encoder)

    @staticmethod
    def component_of(param_name: str) -> str:
        return "path" if param_name.startswith(("states.", "state_encoder.", "treats.")) else "flow"

    def _with_treat(self, h: torch.Tensor, time: torch.Tensor, tpath: torch.Tensor) -> torch.Tensor:
        """흐름 조건 h에 질의 시각(⌈t⌉시)의 처치 임베딩을 더한다. tpath [N, 24](−1 모름)."""
        t = torch.where(tpath < 0, torch.full_like(tpath, TX_UNKNOWN), tpath)
        return h + self.treat_cond(t.gather(1, hour_index(time)))

    def _state_memory(self, batch: ForecastBatch | None, c: dict):
        if self.state_encoder is None:
            return c["memory"], c["memory_valid"]
        return self.state_encoder.encode_history(batch)

    def _path_log_prob(self, mem, valid, path, s=None):
        if isinstance(self.states, StateDecoder):
            return self.states.log_prob(mem, valid, path, s)
        return self.states.log_prob(self.states.context(mem, valid), path)

    # ----- 질의 정렬 -----
    def _sort_order(self, batch: ForecastBatch) -> torch.Tensor:
        """(시각, 변수 ID) 순, padding은 뒤로. 같은 키는 입력 순서를 유지한다."""
        # MPS는 float64를 지원하지 않으므로 합친 키 대신 안정 정렬을 두 번 한다(변수 → 시각).
        by_var = torch.argsort(batch.query_var, dim=-1, stable=True)
        time = torch.where(batch.query_mask, batch.query_time, torch.full_like(batch.query_time, float("inf")))
        by_time = torch.argsort(torch.gather(time, 1, by_var), dim=-1, stable=True)
        return torch.gather(by_var, 1, by_time)

    def condition(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
        """정렬된 질의와 조건 h. 2단계 guidance에서 flow를 직접 다룰 때도 쓴다."""
        perm = self._sort_order(batch)
        time = torch.gather(batch.query_time, 1, perm)
        var = torch.gather(batch.query_var, 1, perm)
        mask = torch.gather(batch.query_mask, 1, perm)
        memory, memory_valid = self.encoder.encode_history(batch)
        h = self.encoder.condition_queries(memory, memory_valid, time, var, mask)
        return {"perm": perm, "time": time, "var": var, "mask": mask, "h": h,
                "memory": memory, "memory_valid": memory_valid}

    def _state_query(self, var: torch.Tensor) -> torch.Tensor:
        return (var == self.cfg.ss_var) | (var == self.cfg.death_var)

    def flow_mask(self, var: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Flow가 맡는 질의. 이산 상태 사슬이 있으면 support_state·death는 뺀다."""
        return mask & ~self._state_query(var) if self.cfg.discrete_states else mask

    # ----- 밀도 -----
    def log_prob_parts(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
        """사례별 로그우도 성분: flow(연속 질의, 이산 사슬이 없으면 전부)와 path(상태 사슬), 각 개수.
        FM이면 flow 자리는 CFM 손실의 −½배다(models/fm.py). 학습 중 cfg_drop이면 흐름 쪽 조건(전략·상태 경로·
        처치 경로)을 그 확률로 뺀다(NF·FM 공통). 상태·처치 사슬은 전용 인코더로 늘 전략을 본다."""
        fm = self.is_fm
        fb, drop = batch, None
        if self.training and getattr(self.cfg, "cfg_drop", 0.0) > 0:
            # 무조건 쪽은 전략 정보를 모두 뺀다: 전략 임베딩 + 흐름에 들어가는 상태·처치 경로(사슬 학습은 그대로)
            drop = torch.rand(batch.batch_size, device=batch.strategy.device) < self.cfg.cfg_drop
            fb = replace(batch, strategy=torch.where(drop, torch.full_like(batch.strategy, -1), batch.strategy))
        unk = lambda x: x if drop is None else torch.where(drop.unsqueeze(-1), torch.full_like(x, -1), x)  # noqa: E731
        c = self.condition(fb)
        y = torch.gather(batch.query_value, 1, c["perm"])
        fmask = self.flow_mask(c["var"], c["mask"])
        h = c["h"]
        out = {}
        if self.cfg.discrete_states:
            path = batch.state_path
            if path.shape != (batch.batch_size, N_HOURS):
                raise ValueError("이산 상태 사슬 모델에는 batch.state_path [B, 24]가 필요합니다.")
            mem, valid = self._state_memory(batch, c)
            s = None
            if self.cfg.abrupt_cond:
                s = batch.abrupt
                if s.shape != (batch.batch_size,):
                    raise ValueError("급변 조건 모델에는 batch.abrupt [B]가 필요합니다.")
                mu, sd = self.states.abrupt_dist(mem, batch.abrupt_pre)
                known = torch.isfinite(s)
                ll = -0.5 * ((torch.nan_to_num(s) - mu) / sd) ** 2 - torch.log(sd) - 0.5 * _LOG_2PI
                out["abrupt"], out["abrupt_n"] = torch.where(known, ll, torch.zeros_like(ll)), known.long()
            out["path"], out["path_n"] = self._path_log_prob(mem, valid, path, s)
            if self.treats is not None:
                tp = batch.treat_path
                if tp.shape != (batch.batch_size, N_HOURS):
                    raise ValueError("처치 사슬 모델에는 batch.treat_path [B, 24]가 필요합니다.")
                out["treat"], out["treat_n"] = self.treats.log_prob(mem, valid, tp, batch.treat0, path)
                h = self._with_treat(h, c["time"], unk(tp))
            h = self.path_cond(h, c["time"], unk(path), s)
        if fm:
            gen = None if self.training else torch.Generator().manual_seed(0)  # 검증 손실은 같은 τ·z로
            mu = self._fm_prior_mean(batch.anchor, c["var"])
            out["flow"] = cfm_loss(self.flow, y if mu is None else y - mu, h, fmask, gen, c["time"], c["var"],
                                   self._fm_noise_fn(c["time"], c["var"], fmask))
        else:
            out["flow"] = self._flow_log_density(y, h, fmask)
        out["flow_n"] = fmask.sum(-1)
        return out

    def _flow_log_density(self, y, h, fmask) -> torch.Tensor:
        """NF 연속 질의의 정확한 로그 밀도(논문 식 3) [N]."""
        z, logdet = self.flow(y, h, fmask)
        return _masked(-0.5 * (z**2 + _LOG_2PI), fmask).sum(-1) + logdet

    @property
    def is_fm(self) -> bool:
        return getattr(self.cfg, "generator", "nf") == "fm"

    def _decode(self, z, h, fmask, h_null=None, mu=None, time=None, var=None):
        """기저 잡음 z → 연속 질의 값. NF는 역변환, FM은 ODE 적분(h_null이면 classifier-free guidance).
        mu [N, Q]를 주면(FM의 fm_prior) 적분 결과(y − μ 공간)에 μ를 더한다. time·var [N, Q]: 질의 시각·변수
        (FM 상관 base noise가 쓴다)."""
        if self.is_fm:
            noise = self._fm_noise_fn(time, var, fmask)
            if noise is not None:
                z = noise(z)
            y = integrate(self.flow, z, h, fmask, self.fm_steps, h_null, self.cfg_w, time, var)
            return y if mu is None else y + torch.where(fmask, mu, torch.zeros_like(mu))
        return self.flow.inverse(z, h, fmask)

    def _fm_noise_fn(self, time, var, fmask):
        """fm_noise = "gp"이면 독립 표준 정규 → 상관 base noise로 바꾸는 함수, 아니면 None.
        학습(cfm_loss)과 생성(_decode)이 같은 함수를 쓴다."""
        if not self.is_fm or getattr(self.cfg, "fm_noise", "iid") != "gp":
            return None
        if time is None or var is None:
            raise ValueError("fm_noise = 'gp'에는 질의 시각·변수(time, var)가 필요하다.")
        cs = float(getattr(self.cfg, "fm_noise_cross_scale", 0.0))
        ce = float(getattr(self.cfg, "fm_noise_cross_ell", 1.0))
        return lambda eps: correlated_noise(eps, time, var, fmask, self.fm_rho, self.fm_ell, self.fm_nug,
                                            self.fm_cross, cs, ce)

    @torch.no_grad()
    def fm_residuals(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
        """FM mix 구조의 조건부 잔차 e = (y − μ) − m(h) [B, Q](흐름 질의 밖은 NaN)와 질의 시각·변수(정렬 순서).

        상관 base noise의 모수를 추정할 때 쓴다(fit_fm_noise.py). h는 log_prob_parts와 같은 조건(관측된 상태·처치
        경로, cfg_drop 없음)이고, m은 MixVelocityField의 평균 head, μ는 fm_prior의 중심(없으면 0)이다.
        """
        if not self.is_fm or not hasattr(self.flow, "mean_of"):
            raise ValueError("fm_residuals에는 FM mix 구조(fm_arch = 'mix')가 필요하다.")
        c = self.condition(batch)
        y = torch.gather(batch.query_value, 1, c["perm"])
        fmask = self.flow_mask(c["var"], c["mask"])
        h = c["h"]
        if self.cfg.discrete_states:
            s = batch.abrupt if self.cfg.abrupt_cond else None
            if self.treats is not None:
                h = self._with_treat(h, c["time"], batch.treat_path)
            h = self.path_cond(h, c["time"], batch.state_path, s)
        mu = self._fm_prior_mean(batch.anchor, c["var"])
        e = (y if mu is None else y - mu) - self.flow.mean_of(h)
        return {"e": torch.where(fmask, e, torch.full_like(e, float("nan"))), "time": c["time"], "var": c["var"]}

    def _fm_prior_mean(self, anchor: torch.Tensor, var: torch.Tensor) -> torch.Tensor | None:
        """FM base noise의 중심 μ [N, Q](cfg.fm_prior = "locf"): 질의 변수의 마지막 정규화 관측값.
        anchor [N, V_out, 3] = [마지막 값, log1p(경과 h), 관측 여부], var [N, Q]. 관측이 없으면 0. "none"이면 None.
        μ는 이력에서만 정해지므로 classifier-free guidance의 무조건 쪽에도 같은 μ를 쓴다."""
        if not self.is_fm or getattr(self.cfg, "fm_prior", "none") == "none":
            return None
        idx = var.clamp(0, anchor.shape[1] - 1).unsqueeze(-1).expand(-1, -1, anchor.shape[-1])
        a = torch.gather(anchor, 1, idx)  # [N, Q, 3]
        return a[..., 0] * a[..., 2]

    def log_prob(self, batch: ForecastBatch, abrupt_weight: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """사례별 log p(Y | H) [B]와 로그우도에 들어간 항 수 [B](흐름 질의 + 상태 사슬 시각 + 급변 점수).

        abrupt_weight: 학습 목적에서 급변 점수 항의 가중(항 수도 같은 배수로 센다). 1이면 로그우도 그대로.
        급변 점수는 사례당 1항이라 사슬 24항·연속 질의 100여 항 사이에서 거의 학습되지 않는다(strategy_v8)."""
        p = self.log_prob_parts(batch)
        logp, n = p["flow"], p["flow_n"].to(p["flow"].dtype)
        for k, wk in (("path", 1.0), ("treat", 1.0), ("abrupt", abrupt_weight)):
            if k in p:
                logp, n = logp + wk * p[k], n + wk * p[f"{k}_n"].to(logp.dtype)
        return logp, n

    def nll(self, batch: ForecastBatch) -> torch.Tensor:
        """실제 질의 하나당 평균 음의 로그우도."""
        logp, n = self.log_prob(batch)
        return -logp.sum() / n.sum().clamp(min=1)

    # ----- 생성 -----
    @torch.no_grad()
    def sample(
        self,
        batch: ForecastBatch,
        n_samples: int,
        generator: torch.Generator | None = None,
        first_allowed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[n_samples, B, Q] 정규화 값. 입력 질의 순서를 따르며 padding 질의는 NaN.

        잡음은 CPU에서 만들어 장치로 옮기므로, 같은 seed면 장치가 달라도 같은 잡음을 쓴다.
        first_allowed [B, 6] bool: 상태 사슬의 첫 시각 상태를 제한한다(상태 제약 조건화, guidance/sampler.py).
        """
        if first_allowed is not None and not self.cfg.discrete_states:
            raise ValueError("첫 상태 제약에는 이산 상태 사슬(discrete_states)이 필요합니다.")
        c = self.condition(batch)
        B, Q, d = c["h"].shape
        h = c["h"].unsqueeze(0).expand(n_samples, B, Q, d).reshape(n_samples * B, Q, d)
        mask = c["mask"].unsqueeze(0).expand(n_samples, B, Q).reshape(n_samples * B, Q)
        z = torch.randn(n_samples * B, Q, generator=generator).to(h.device, h.dtype)
        h_null = None
        self.last_log_ratio = None
        if self.cfg_w != 1.0 and self.encoder.strategy_null is not None:
            c0 = self.condition(replace(batch, strategy=torch.full_like(batch.strategy, -1)))
            h_null = c0["h"].unsqueeze(0).expand(n_samples, B, Q, d).reshape(n_samples * B, Q, d)
        if self.cfg.discrete_states:
            y_sorted = self._sample_with_states(batch, c, z, h, mask, n_samples, generator,
                                                first_allowed, h_null).reshape(n_samples, B, Q)
        else:
            mu = self._fm_prior_mean(batch.anchor, c["var"])
            mu = None if mu is None else self._expand(mu, n_samples)
            y_sorted = self._decode(z, h, mask, h_null, mu, self._expand(c["time"], n_samples),
                                    self._expand(c["var"], n_samples)).reshape(n_samples, B, Q)

        perm = c["perm"].unsqueeze(0).expand(n_samples, B, Q)
        y = torch.empty_like(y_sorted).scatter_(-1, perm, y_sorted)
        valid = batch.query_mask.unsqueeze(0).expand(n_samples, B, Q)
        return torch.where(valid, y, torch.full_like(y, float("nan")))

    def _expand(self, x: torch.Tensor, n: int) -> torch.Tensor:
        return x.unsqueeze(0).expand(n, *x.shape).reshape(n * x.shape[0], *x.shape[1:])

    @torch.no_grad()
    def predict_abrupt(self, batch: ForecastBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """급변 점수 예측 분포 p(s | H, a)의 평균 [B]과 표준편차 [B](진단용)."""
        if not self.cfg.abrupt_cond:
            raise ValueError("급변 조건 모델(--abrupt)이 아닙니다.")
        c = self.condition(batch) if self.state_encoder is None else None
        mem, _ = self._state_memory(batch, c)
        return self.states.abrupt_dist(mem, batch.abrupt_pre)

    @torch.no_grad()
    def draw_abrupt(self, batch: ForecastBatch, n_samples: int, generator: torch.Generator | None = None,
                    cond: dict | None = None) -> torch.Tensor:
        """생성에 쓸 급변 점수 [n_samples·B](표본 우선 순서). 예측 분포 N(μ, σ²)에서 뽑고 [−3, 3]으로 자른다.

        abrupt_mode = "actual"이면 batch.abrupt를 쓴다(모르는 사례는 예측 분포에서). 실제 점수를 주면 생성이
        그만큼 급격해지는지 보는 점검용이다(실제 미래 정보를 쓰므로 예측 성능 평가에는 쓰지 않는다).
        """
        c = cond if cond is not None else self.condition(batch)
        mem, _ = self._state_memory(batch, c)
        mu, sd = self.states.abrupt_dist(mem, batch.abrupt_pre)
        eps = torch.randn(n_samples, mem.shape[0], generator=generator).to(mem.device, mem.dtype)
        s = (mu.unsqueeze(0) + sd.unsqueeze(0) * eps).clamp(-3.0, 3.0)  # [n, B]
        if self.abrupt_mode == "actual":
            a = batch.abrupt.to(s.dtype).unsqueeze(0).expand_as(s)
            s = torch.where(torch.isfinite(a), a, s)
        self.last_abrupt = s.detach()
        return s.reshape(-1)

    def sample_paths(self, batch: ForecastBatch, n_samples: int, generator: torch.Generator | None = None,
                     cond: dict | None = None, s: torch.Tensor | None = None,
                     first_allowed: torch.Tensor | None = None) -> torch.Tensor:
        """상태 경로만 [n_samples·B, 24](표본 우선 순서). 0..4 support_state, 5 사망. s: 급변 점수 [n·B]."""
        c = cond if cond is not None else self.condition(batch)
        mem, valid = self._state_memory(batch, c)
        B = mem.shape[0]
        u = torch.rand(n_samples * B, N_HOURS, generator=generator).to(mem.device, mem.dtype)
        if isinstance(self.states, StateDecoder):
            sb = None if s is None else s.reshape(n_samples, B).transpose(0, 1)  # [B, n]
            p = self.states.sample(mem, valid, u.reshape(n_samples, B, N_HOURS).transpose(0, 1), sb,
                                   first_allowed)  # [B, n, 24]
            return p.transpose(0, 1).reshape(n_samples * B, N_HOURS)
        if first_allowed is not None:
            raise ValueError("첫 상태 제약(first_allowed)에는 path_arch='decoder' 상태 사슬이 필요합니다.")
        return self.states.sample(self._expand(self.states.context(mem, valid), n_samples), u)

    @torch.no_grad()
    def sample_treats(self, batch: ForecastBatch, path: torch.Tensor, n_samples: int,
                      generator: torch.Generator | None = None, cond: dict | None = None) -> torch.Tensor:
        """상태 경로 path [n·B, 24](표본 우선)를 조건으로 처치 경로 [n·B, 24]를 뽑는다(사망 뒤 −1)."""
        c = cond if cond is not None else self.condition(batch)
        mem, valid = self._state_memory(batch, c)
        B = mem.shape[0]
        u = torch.rand(n_samples * B, N_HOURS, generator=generator).to(mem.device, mem.dtype)
        sp = path.reshape(n_samples, B, N_HOURS).transpose(0, 1)
        t = self.treats.sample(mem, valid, u.reshape(n_samples, B, N_HOURS).transpose(0, 1), batch.treat0, sp,
                               self.fixed_treat)
        return t.transpose(0, 1).reshape(n_samples * B, N_HOURS)

    @torch.no_grad()
    def first_state_probs(self, batch: ForecastBatch) -> torch.Tensor:
        """첫 시각(+1h) 상태 분포 [B, 6](0..4 support_state, 5 사망). decoder 상태 사슬 전용."""
        if not isinstance(self.states, StateDecoder):
            raise ValueError("path_arch='decoder' 상태 사슬이 필요합니다.")
        c = self.condition(batch) if self.state_encoder is None else None
        mem, valid = self._state_memory(batch, c)
        return self.states.first_probs(mem, valid)

    def _sample_with_states(self, batch, c, z, h, mask, n, generator, first_allowed=None, h_null=None) -> torch.Tensor:
        """경로를 뽑고, 그 경로를 조건으로 연속 질의를 흐름에서 뽑은 뒤 상태 질의 자리를 채운다. [n·B, Q]"""
        s = self.draw_abrupt(batch, n, generator, cond=c) if self.cfg.abrupt_cond else None
        path = self.sample_paths(batch, n, generator, cond=c, s=s, first_allowed=first_allowed)
        time, var = self._expand(c["time"], n), self._expand(c["var"], n)
        fmask = self.flow_mask(var, mask)
        B = batch.batch_size
        self.last_path = path.reshape(n, B, N_HOURS)
        if self.treats is not None:
            tpath = self.sample_treats(batch, path, n, generator, cond=c)
            self.last_treat = tpath.reshape(n, B, N_HOURS)
            h = self._with_treat(h, time, tpath)
            if h_null is not None:
                h_null = self._with_treat(h_null, time, torch.full_like(tpath, -1))
        if h_null is not None:  # 무조건 쪽: 전략·상태·처치 경로 모두 모름(학습의 cfg_drop과 같게)
            h_null = self.path_cond(h_null, time, torch.full_like(path, -1), s)
        hc = self.path_cond(h, time, path, s)
        y = self._decode(z, hc, fmask, h_null, self._fm_prior_mean(self._expand(batch.anchor, n), var), time, var)
        if h_null is not None and not self.is_fm:
            # NF: 정확한 밀도 비. CFGSampler가 [·]^(w−1)로 재표집해 p(Y|H,c)^w p(Y|H)^(1−w)에서 뽑는다
            self.last_log_ratio = (self._flow_log_density(y, hc, fmask)
                                   - self._flow_log_density(y, h_null, fmask)).reshape(n, B)
        idx = hour_index(time)
        dead = (path.gather(1, idx) == DEAD).to(y.dtype)
        ss = carry_alive(path).gather(1, idx).to(y.dtype)
        y = torch.where(var == self.cfg.ss_var, (ss - self.cfg.ss_center) / self.cfg.ss_scale, y)
        return torch.where(var == self.cfg.death_var, dead, y)
