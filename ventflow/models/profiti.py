"""ProFITi: 조건부 삼각 정규화 흐름(project_plan.md 5.2의 1단계).

참고: Yalavarthy et al., "Probabilistic Forecasting of Irregularly Sampled Time Series with Missing
Values via Conditional Normalizing Flows" (ProFITi). 질의 집합 Y = {(t_k, c_k, y_k)}의 공동 분포
p(Y | H)를, 질의별 조건 h_k로 매개한 가역 변환 z = f(y; h)와 표준정규 기저 분포로 표현한다.

흐름 한 블록 = [조건부 affine → SITA → Shiesh]. 마지막에 조건부 affine을 하나 더 둔다.
- 조건부 affine: z_k = y_k · exp(s(h_k)) + t(h_k). 원소별.
- SITA(sorted invertible triangular attention): z = A y. A는 h로만 만든 하삼각 행렬이고 대각은 양수라
  가역이며 log|det| = Σ log A_kk. 질의를 (시각, 변수 ID) 순으로 정렬해 삼각 구조의 순서를 고정한다.
  비대각은 tanh 점수를 행마다 1 + Σ|점수|로 나누고 ρ·A_kk를 곱해 행 대각 우세(Σ_j |A_kj| < ρ·A_kk)로
  만든다. 그래서 생성 때의 삼각 풀이 증폭이 1/(1−ρ)로 묶이고, 학습(Q ≤ 256)보다 긴 질의 집합에서도
  역변환이 폭주하지 않는다(원 논문에서 바꾼 부분). 예전의 "행 위치의 제곱근으로 나누기"는 Q ≈ 900에서
  샘플이 1e16까지 커졌다.
- Shiesh: v = asinh(e^b · sinh(b·u)) / b. 원소별 가역 활성화이며 |u|가 크면 기울기가 1로 수렴해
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
from .fm import VelocityField, cfm_loss, integrate
from .states import (DEAD, N_HOURS, N_TX, TX_UNKNOWN, PathConditioner, StateDecoder, StatePathModel, TreatDecoder,
                     carry_alive, hour_index)

_LOG_2PI = math.log(2 * math.pi)
_SHIESH_THRESHOLD = 20.0


def _masked(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, x, torch.zeros_like(x))


class ConditionalAffine(nn.Module):
    def __init__(self, d_model: int, max_log_scale: float = 3.0):
        super().__init__()
        self.max_log_scale = max_log_scale
        self.net = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.net(h)
        m = self.max_log_scale
        return m * torch.tanh(raw[..., 0] / m), raw[..., 1]

    def forward(self, y, h, mask):
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return y * torch.exp(s) + t, s.sum(-1)

    def inverse(self, z, h, mask):
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return (z - t) * torch.exp(-s)


class SITA(nn.Module):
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
        Q = h.shape[1]
        scores = torch.tanh(self.q(h) @ self.k(h).transpose(1, 2) * self.scale)
        idx = torch.arange(Q, device=h.device)
        strict_lower = idx[:, None] > idx[None, :]
        pair = mask[:, :, None] & mask[:, None, :] & strict_lower
        diag = F.softplus(self.diag(h).squeeze(-1)) + self.eps
        diag = torch.where(mask, diag, torch.ones_like(diag))
        w = torch.where(pair, scores, torch.zeros_like(scores))
        if self.norm == "row":
            # Σ_j |A_ij| = ρ·d_i·S/(1+S) < ρ·d_i (S = Σ_j |w_ij|). D⁻¹A = I + N, ‖N‖_∞ < ρ이므로
            # ‖(D⁻¹A)⁻¹‖_∞ ≤ 1/(1−ρ): 역변환(삼각 풀이)의 증폭이 질의 수와 무관하게 묶인다.
            off = self.rho * diag[..., None] * w / (1.0 + w.abs().sum(-1, keepdim=True))
        else:
            off = w * torch.rsqrt(idx.clamp(min=1).to(h.dtype))[None, :, None]
        return off + torch.diag_embed(diag), diag

    def forward(self, y, h, mask):
        A, diag = self.matrix(h, mask)
        z = (A @ y.unsqueeze(-1)).squeeze(-1)
        return z, _masked(torch.log(diag), mask).sum(-1)

    def inverse(self, z, h, mask):
        A, _ = self.matrix(h, mask)
        return torch.linalg.solve_triangular(A, z.unsqueeze(-1), upper=False).squeeze(-1)


def _shiesh_core(x: torch.Tensor, c: float) -> torch.Tensor:
    """asinh(e^c · sinh(x)). |x|가 크면 sign(x)·(|x| + c)로 근사해 overflow를 막는다(오차 ~e^-40)."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD)
    exact = torch.asinh(math.exp(c) * torch.sinh(xc))
    approx = torch.sign(x) * (x.abs() + c)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, approx)


def _shiesh_log_derivative(x: torch.Tensor, c: float) -> torch.Tensor:
    """d/dx asinh(e^c sinh x)의 로그. |x|가 크면 0으로 수렴한다."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD)
    exact = c + torch.log(torch.cosh(xc)) - 0.5 * torch.log1p(math.exp(2 * c) * torch.sinh(xc) ** 2)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, torch.zeros_like(x))


class Shiesh(nn.Module):
    def __init__(self, b: float = 1.0):
        super().__init__()
        self.b = b

    def forward(self, u, h, mask):
        b = self.b
        v = _shiesh_core(b * u, b) / b
        logdet = _masked(_shiesh_log_derivative(b * u, b), mask).sum(-1)
        return torch.where(mask, v, u), logdet

    def inverse(self, v, h, mask):
        b = self.b
        u = _shiesh_core(b * v, -b) / b
        return torch.where(mask, u, v)


class ConditionalTriangularFlow(nn.Module):
    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(cfg.n_flow_blocks):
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
        self.flow = VelocityField(cfg) if gen == "fm" else ConditionalTriangularFlow(cfg)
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

    def _path_log_prob(self, mem, valid, path, s=None, strategy=None, clf_feat=None):
        if isinstance(self.states, StateDecoder):
            return self.states.log_prob(mem, valid, path, s, strategy=strategy, clf_feat=clf_feat)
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
        """정렬된 질의와 조건 h. 2단계 guidance에서 흐름을 직접 다룰 때도 쓴다."""
        perm = self._sort_order(batch)
        time = torch.gather(batch.query_time, 1, perm)
        var = torch.gather(batch.query_var, 1, perm)
        mask = torch.gather(batch.query_mask, 1, perm)
        memory, memory_valid = self.encoder.encode_history(batch)
        h = self.encoder.condition_queries(
            memory, memory_valid, time, var, mask, anchor=batch.anchor, strategy=batch.strategy
        )
        return {"perm": perm, "time": time, "var": var, "mask": mask, "h": h,
                "memory": memory, "memory_valid": memory_valid}

    def _state_query(self, var: torch.Tensor) -> torch.Tensor:
        return (var == self.cfg.ss_var) | (var == self.cfg.death_var)

    def flow_mask(self, var: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """흐름이 맡는 질의. 이산 상태 사슬이 있으면 support_state·death는 뺀다."""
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
            uses_ext_clf = int(getattr(self.cfg, "abrupt_clf_bins", 0)) > 0
            if self.cfg.abrupt_cond:
                s = batch.abrupt
                if s.shape != (batch.batch_size,):
                    raise ValueError("급변 조건 모델에는 batch.abrupt [B]가 필요합니다.")
                if not uses_ext_clf:
                    mu, sd = self.states.abrupt_dist(mem, batch.abrupt_pre, batch.clf_feat)
                    known = torch.isfinite(s)
                    ll = -0.5 * ((torch.nan_to_num(s) - mu) / sd) ** 2 - torch.log(sd) - 0.5 * _LOG_2PI
                    out["abrupt"], out["abrupt_n"] = torch.where(known, ll, torch.zeros_like(ll)), known.long()
            out["path"], out["path_n"] = self._path_log_prob(
                mem, valid, path, s, strategy=batch.strategy, clf_feat=batch.clf_feat
            )
            if self.treats is not None:
                tp = batch.treat_path
                if tp.shape != (batch.batch_size, N_HOURS):
                    raise ValueError("처치 사슬 모델에는 batch.treat_path [B, 24]가 필요합니다.")
                out["treat"], out["treat_n"] = self.treats.log_prob(mem, valid, tp, batch.treat0, path)
                h = self._with_treat(h, c["time"], unk(tp))
            cf_flow = (
                batch.clf_feat
                if drop is None or batch.clf_feat.numel() == 0
                else torch.where(drop.unsqueeze(-1), torch.zeros_like(batch.clf_feat), batch.clf_feat)
            )
            h = self.path_cond(
                h, c["time"], unk(path), s,
                var=c["var"], anchor=batch.anchor, strategy=fb.strategy, clf_feat=cf_flow,
            )
        if fm:
            gen = None if self.training else torch.Generator().manual_seed(0)  # 검증 손실은 같은 τ·z로
            out["flow"] = cfm_loss(self.flow, y, h, fmask, gen)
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

    def _decode(self, z, h, fmask, h_null=None):
        """기저 잡음 z → 연속 질의 값. NF는 역변환, FM은 ODE 적분(h_null이면 classifier-free guidance)."""
        if self.is_fm:
            return integrate(self.flow, z, h, fmask, self.fm_steps, h_null, self.cfg_w)
        return self.flow.inverse(z, h, fmask)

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
            y_sorted = self._decode(z, h, mask, h_null).reshape(n_samples, B, Q)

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
        if int(getattr(self.cfg, "abrupt_clf_bins", 0)) > 0:
            return self.states.abrupt_dist(batch.static, batch.abrupt_pre, batch.clf_feat)
        c = self.condition(batch) if self.state_encoder is None else None
        mem, _ = self._state_memory(batch, c)
        return self.states.abrupt_dist(mem, batch.abrupt_pre, batch.clf_feat)

    @torch.no_grad()
    def draw_abrupt(self, batch: ForecastBatch, n_samples: int, generator: torch.Generator | None = None,
                    cond: dict | None = None) -> torch.Tensor:
        """생성에 쓸 연속 급변 점수 [n_samples·B](표본 우선 순서).

        - abrupt_clf_bins > 0이면 분포형 급변 분류기의 구간 확률(batch.abrupt_cdf)에서 계층화 역CDF 표집으로
          연속 점수 s ∈ [-3, 3]를 뽑는다(수축 없는 꼬리 보존).
        - 그 밖에는 내부 정규분포 N(μ, σ²)에서 뽑고 [-3, 3]으로 자른다.
        - abrupt_mode = "actual"이면 batch.abrupt를 쓴다(구조 점검용).
        """
        B = batch.batch_size
        n_bins = int(getattr(self.cfg, "abrupt_clf_bins", 0))
        if n_bins > 0:
            if batch.abrupt_cdf.shape != (B, n_bins):
                raise ValueError(f"분포형 급변 분류기 모델에는 batch.abrupt_cdf [B, {n_bins}]가 필요합니다.")
            from ventflow.guidance.abrupt_classifier import sample_continuous_from_bins_torch

            # 사례별 계층화(stratified) 균일 난수: n_samples개 표본이 분류기 CDF 전 구간을 고르게 덮되 무작위 순열 적용
            u_jit = torch.rand(n_samples, B, generator=generator)
            strata = (torch.arange(n_samples, dtype=torch.float32).unsqueeze(1) + u_jit) / max(n_samples, 1)
            perm_noise = torch.rand(n_samples, B, generator=generator)
            order = torch.argsort(perm_noise, dim=0)
            u = torch.gather(strata, 0, order).to(batch.abrupt_cdf.device, batch.abrupt_cdf.dtype)
            s = sample_continuous_from_bins_torch(batch.abrupt_cdf, u)
        else:
            c = cond if cond is not None else self.condition(batch)
            mem, _ = self._state_memory(batch, c)
            mu, sd = self.states.abrupt_dist(mem, batch.abrupt_pre, batch.clf_feat)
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
            p = self.states.sample(
                mem, valid, u.reshape(n_samples, B, N_HOURS).transpose(0, 1), sb,
                first_allowed, strategy=batch.strategy, clf_feat=batch.clf_feat,
            )  # [B, n, 24]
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
        return self.states.first_probs(mem, valid, strategy=batch.strategy, clf_feat=batch.clf_feat)

    def _sample_with_states(self, batch, c, z, h, mask, n, generator, first_allowed=None, h_null=None) -> torch.Tensor:
        """경로를 뽑고, 그 경로를 조건으로 연속 질의를 흐름에서 뽑은 뒤 상태 질의 자리를 채운다. [n·B, Q]"""
        s = self.draw_abrupt(batch, n, generator, cond=c) if self.cfg.abrupt_cond else None
        path = self.sample_paths(batch, n, generator, cond=c, s=s, first_allowed=first_allowed)
        time, var = self._expand(c["time"], n), self._expand(c["var"], n)
        anc = self._expand(batch.anchor, n)
        strat = self._expand(batch.strategy, n)
        cf_exp = self._expand(batch.clf_feat, n) if batch.clf_feat.numel() > 0 else batch.clf_feat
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
            cf_zero = torch.zeros_like(cf_exp) if cf_exp.numel() > 0 else cf_exp
            h_null = self.path_cond(
                h_null, time, torch.full_like(path, -1), s,
                var=var, anchor=anc, strategy=torch.full_like(strat, -1), clf_feat=cf_zero,
            )
        hc = self.path_cond(h, time, path, s, var=var, anchor=anc, strategy=strat, clf_feat=cf_exp)
        y = self._decode(z, hc, fmask, h_null)
        if h_null is not None and not self.is_fm:
            # NF: 정확한 밀도 비. CFGSampler가 [·]^(w−1)로 재표집해 p(Y|H,c)^w p(Y|H)^(1−w)에서 뽑는다
            self.last_log_ratio = (self._flow_log_density(y, hc, fmask)
                                   - self._flow_log_density(y, h_null, fmask)).reshape(n, B)
        idx = hour_index(time)
        dead = (path.gather(1, idx) == DEAD).to(y.dtype)
        ss = carry_alive(path).gather(1, idx).to(y.dtype)
        y = torch.where(var == self.cfg.ss_var, (ss - self.cfg.ss_center) / self.cfg.ss_scale, y)
        return torch.where(var == self.cfg.death_var, dead, y)
