"""환자 이력으로 이후 24시간의 호흡 보조 상태와 처치 경로를 한 시간씩 예측한다.

호흡 보조 5종과 사망을 별도 범주로 예측해 범주 사이의 중간값이 생기는 문제를 막는다.
연속값 generator는 학습 때 관측 상태 경로를, 생성할 때 샘플링한 상태 경로를 조건으로 받는다.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .encoder import TimeEncoding, _safe_padding_mask

N_HOURS = 24
N_STATES = 6  # 0..4 support_state, 5 사망
DEAD = 5
UNKNOWN = 6  # 입력 전용
START = 4  # t₀ 직전 상태
# 처치 사슬(strategy_v9): 시간별 진정제·승압제 on/off의 결합 범주 = 진정제 + 2·승압제
N_TX = 4  # 0 없음, 1 진정제만, 2 승압제만, 3 둘 다
TX_UNKNOWN = 4  # 입력 전용


def hour_index(t: torch.Tensor) -> torch.Tensor:
    """질의 시각에 적용할 상태를 찾기 위해 시간을 경로 인덱스 0~23으로 바꾼다. 예를 들어 1.5시간은 2시간 시점에 해당한다."""
    return (torch.ceil(t).clamp(1, N_HOURS) - 1).long()


def carry_alive(path: torch.Tensor) -> torch.Tensor:
    """호흡 보조 출력 칸을 채우기 위해 사망이나 미관측 시각에는 마지막으로 확인된 생존 상태를 이어 쓴다."""
    out = path.clone()
    carry = torch.full_like(path[:, 0], START)
    for h in range(path.shape[1]):
        alive = (path[:, h] >= 0) & (path[:, h] != DEAD)
        carry = torch.where(alive, path[:, h], carry)
        out[:, h] = carry
    return out


class CrossBlock(nn.Module):
    """각 질의가 참조 토큰에서 필요한 정보를 골라 자기 벡터에 반영한다."""

    def __init__(self, d: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, mem_valid):
        a, _ = self.attn(self.n1(x), mem, mem, key_padding_mask=_safe_padding_mask(mem_valid), need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.n2(x)))


class StatePathModel(nn.Module):
    """시간별 환자 이력 표현을 한 번 계산해 상태 경로 전체에서 재사용한다(path_arch="ctx")."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.ctx = CrossBlock(d, cfg.n_heads, cfg.dim_ff, cfg.dropout)
        self.prev_emb = nn.Embedding(N_STATES + 1, d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout, batch_first=True, norm_first=True)
        self.chain = nn.TransformerEncoder(layer, cfg.n_path_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_STATES))
        self.register_buffer("hours", torch.arange(1, N_HOURS + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("causal", torch.triu(torch.ones(N_HOURS, N_HOURS, dtype=torch.bool), 1), persistent=False)

    def context(self, memory: torch.Tensor, memory_valid: torch.Tensor) -> torch.Tensor:
        """경로를 샘플링하기 전에 각 시간의 질의가 환자 이력에서 필요한 정보를 읽어 둔다."""
        q = self.time_enc(self.hours).unsqueeze(0).expand(memory.shape[0], -1, -1)
        return self.ctx(q, memory, memory_valid)

    @staticmethod
    def previous(path: torch.Tensor) -> torch.Tensor:
        """각 시간을 예측할 때 직전 상태를 입력하도록 경로를 한 칸 민다. 첫 입력은 결정 시점의 침습 환기 상태다."""
        prev = torch.cat([torch.full_like(path[:, :1], START), path[:, :-1]], dim=1)
        return torch.where(prev < 0, torch.full_like(prev, UNKNOWN), prev)

    def logits(self, ctx: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """시간별 환자 이력과 앞선 상태를 바탕으로 다음 상태 6개의 logits를 계산한다."""
        L = prev.shape[1]
        x = self.chain(ctx[:, :L] + self.prev_emb(prev), mask=self.causal[:L, :L])
        lg = self.head(x)
        # 직전 상태가 사망이면 이번 시간도 사망으로 고정한다.
        forced = torch.full_like(lg, -1e9)
        forced[..., DEAD] = 0.0
        return torch.where((prev == DEAD).unsqueeze(-1), forced, lg)

    def log_prob(self, ctx: torch.Tensor, path: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """관측 경로의 log-likelihood와 평가한 시간 수를 계산한다. 미관측 시각과 사망으로 이미 고정된 시각은 제외한다."""
        prev = self.previous(path)
        lp = F.log_softmax(self.logits(ctx, prev), dim=-1)
        ll = lp.gather(-1, path.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        free = (path >= 0) & (prev != DEAD)
        return torch.where(free, ll, torch.zeros_like(ll)).sum(-1), free.sum(-1)

    @torch.no_grad()
    def sample(self, ctx: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """주어진 균일 난수 u로 매시간 상태를 뽑고 다음 시간의 입력으로 넘겨 24시간 경로를 만든다."""
        N = ctx.shape[0]
        prev = torch.full((N, N_HOURS), UNKNOWN, dtype=torch.long, device=ctx.device)
        prev[:, 0] = START
        path = torch.empty((N, N_HOURS), dtype=torch.long, device=ctx.device)
        for h in range(N_HOURS):
            p = torch.softmax(self.logits(ctx, prev[:, : h + 1])[:, h], dim=-1)
            s = (torch.cumsum(p, -1) < u[:, h : h + 1]).sum(-1).clamp(max=N_STATES - 1)
            path[:, h] = s
            if h + 1 < N_HOURS:
                prev[:, h + 1] = s
        return path

    def probs(self, ctx: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
        """관측 경로를 입력했을 때 시간별 상태 확률이 어떻게 바뀌는지 점검한다."""
        return torch.softmax(self.logits(ctx, self.previous(path)), dim=-1)


class AbruptEmbed(nn.Module):
    """급변 점수를 예측 조건에 넣을 벡터로 바꾼다. 점수가 없으면 별도로 학습한 벡터를 쓴다."""

    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(1, d)
        self.unk = nn.Parameter(torch.zeros(d))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        known = torch.isfinite(s)
        e = self.lin(torch.nan_to_num(s).unsqueeze(-1))
        return torch.where(known.unsqueeze(-1), e, self.unk.expand_as(e))


class AbruptFiLM(nn.Module):
    """급변 점수가 연속값 예측에 미치는 영향이 질의 시각마다 달라질 수 있도록 조건 벡터의 크기와 위치를 조절한다."""

    def __init__(self, d: int, horizon: float):
        super().__init__()
        self.s_emb = AbruptEmbed(d)
        self.time_enc = TimeEncoding(d, horizon)
        self.net = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * d))
        # 학습 시작 시 급변 점수가 기존 질의 조건을 바꾸지 않도록 배율 보정과 이동량을 0에서 시작한다.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, time: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """급변 점수와 질의 시각을 함께 읽어 조건 h에 적용할 배율과 이동량을 계산한다."""
        e = self.s_emb(s).unsqueeze(1).expand(-1, h.shape[1], -1)
        gamma, beta = self.net(torch.cat([e, self.time_enc(time)], dim=-1)).chunk(2, dim=-1)
        return h * (1 + gamma) + beta


class PathConditioner(nn.Module):
    """연속값 generator가 예측 시각의 상태와 24시간 상태 변화에 맞는 값을 만들도록 질의 조건을 갱신한다."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.cur = nn.Embedding(N_STATES + 1, d)
        self.tok = nn.Embedding(N_STATES + 1, d)
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.block = CrossBlock(d, cfg.n_heads, cfg.dim_ff, cfg.dropout)
        self.norm = nn.LayerNorm(d)
        self.s_emb = AbruptEmbed(d) if getattr(cfg, "abrupt_cond", False) else None
        self.film = AbruptFiLM(d, cfg.horizon_hours) if getattr(cfg, "abrupt_film", False) else None
        self.register_buffer("hours", torch.arange(1, N_HOURS + 1, dtype=torch.float32), persistent=False)

    def forward(self, h: torch.Tensor, time: torch.Tensor, path: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """각 질의에 해당 시각의 상태를 더한 뒤 Cross-attention으로 나머지 경로 정보도 반영한다."""
        p = torch.where(path < 0, torch.full_like(path, UNKNOWN), path)
        x = h + self.cur(p.gather(1, hour_index(time)))
        if self.s_emb is not None and s is not None:
            x = x + self.s_emb(s).unsqueeze(1)
        tok = self.tok(p) + self.time_enc(self.hours)
        out = self.norm(self.block(x, tok, path >= 0))
        if self.film is not None and s is not None:
            out = self.film(out, time, s)
        return out


# 상태와 처치 경로에 사용하는 Transformer decoder
class ChainLayer(nn.Module):
    """다음 범주를 예측할 수 있도록 같은 경로의 앞선 토큰과 환자의 관측 이력을 함께 읽는 Transformer decoder 층이다."""

    def __init__(self, d: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, mem_valid, causal):
        B, n, L, d = x.shape
        # 각 표본이 자기 경로의 앞선 시간만 참조하도록 표본별로 Self-attention을 적용한다.
        y = self.n1(x).reshape(B * n, L, d)
        a, _ = self.self_attn(y, y, y, attn_mask=causal, need_weights=False)
        x = x + self.drop(a).reshape(B, n, L, d)
        # 같은 환자에서 뽑는 모든 표본이 환자 이력의 복사본 없이 같은 memory를 읽도록 묶는다.
        z = self.n2(x).reshape(B, n * L, d)
        c, _ = self.cross_attn(z, mem, mem, key_padding_mask=_safe_padding_mask(mem_valid), need_weights=False)
        x = x + self.drop(c).reshape(B, n, L, d)
        return x + self.drop(self.ff(self.n3(x)))


class StateDecoder(nn.Module):
    """환자 이력과 앞선 상태를 바탕으로 매시간 호흡 보조 상태 또는 사망을 예측한다.

    각 Transformer decoder 층이 환자 이력을 다시 읽어 상태 전이에 필요한 정보를 반영한다.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.prev_emb = nn.Embedding(N_STATES + 1, d)
        self.layers = nn.ModuleList(ChainLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout) for _ in range(cfg.n_path_layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_STATES))
        if getattr(cfg, "abrupt_cond", False):
            self.s_emb = AbruptEmbed(d)
            # 이전 구간 통계를 쓸 때만 예측기 입력을 넓혀 v6·v7 체크포인트도 읽을 수 있게 한다.
            self.pre_dim = int(getattr(cfg, "abrupt_pre_dim", 0))
            if self.pre_dim:
                self.abrupt_norm = nn.LayerNorm(d)
                self.abrupt_head = nn.Sequential(nn.Linear(d + self.pre_dim, d), nn.GELU(), nn.Linear(d, 2))
            else:
                self.abrupt_norm = None
                self.abrupt_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        else:
            self.s_emb = self.abrupt_head = self.abrupt_norm = None
            self.pre_dim = 0
        self.register_buffer("hours", torch.arange(1, N_HOURS + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("causal", torch.triu(torch.ones(N_HOURS, N_HOURS, dtype=torch.bool), 1), persistent=False)

    def abrupt_dist(self, memory: torch.Tensor, pre: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """환자 이력의 첫 토큰과 설정에 따라 이전 구간 통계를 사용해 급변 점수 분포의 평균과 표준편차를 구한다."""
        x = memory[:, 0]
        if self.pre_dim:
            x = self.abrupt_norm(x)
            if pre is None or pre.shape[-1] != self.pre_dim:
                raise ValueError(f"이 모델의 급변 점수 예측기에는 batch.abrupt_pre [B, {self.pre_dim}]가 필요합니다.")
            x = torch.cat([x, pre.to(x.dtype)], dim=-1)
        out = self.abrupt_head(x)
        return out[:, 0], torch.exp(out[:, 1].clamp(-4, 2))

    def logits(self, memory, memory_valid, prev: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """시간과 직전 상태를 입력해 각 시각의 상태 6개에 대한 logits를 계산한다."""
        L = prev.shape[-1]
        x = self.time_enc(self.hours[:L]) + self.prev_emb(prev)
        if self.s_emb is not None and s is not None:
            x = x + self.s_emb(s).unsqueeze(2)
        for layer in self.layers:
            x = layer(x, memory, memory_valid, self.causal[:L, :L])
        lg = self.head(x)
        # 직전 상태가 사망이면 이번 시간도 사망으로 고정한다.
        forced = torch.full_like(lg, -1e9)
        forced[..., DEAD] = 0.0
        return torch.where((prev == DEAD).unsqueeze(-1), forced, lg)

    def log_prob(self, memory, memory_valid, path: torch.Tensor, s: torch.Tensor | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
        """관측 상태를 다음 시간의 입력으로 사용해 상태 경로의 log-likelihood와 평가한 시간 수를 계산한다."""
        prev = StatePathModel.previous(path)
        lp = F.log_softmax(self.logits(memory, memory_valid, prev.unsqueeze(1),
                                       None if s is None else s.unsqueeze(1))[:, 0], dim=-1)
        ll = lp.gather(-1, path.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        free = (path >= 0) & (prev != DEAD)
        return torch.where(free, ll, torch.zeros_like(ll)).sum(-1), free.sum(-1)

    @torch.no_grad()
    def sample(self, memory, memory_valid, u: torch.Tensor, s: torch.Tensor | None = None,
               first_allowed: torch.Tensor | None = None) -> torch.Tensor:
        """앞서 뽑은 상태를 다음 시간의 입력으로 넘겨 24시간 상태 경로를 생성한다.

        발관·유지 시나리오에 맞는 경로를 바로 뽑도록 first_allowed [B, 6]으로 첫 1시간의 허용 상태를 지정할 수 있다.
        """
        B, n, _ = u.shape
        prev = torch.full((B, n, N_HOURS), UNKNOWN, dtype=torch.long, device=u.device)
        prev[..., 0] = START
        path = torch.empty((B, n, N_HOURS), dtype=torch.long, device=u.device)
        for h in range(N_HOURS):
            p = torch.softmax(self.logits(memory, memory_valid, prev[..., : h + 1], s)[..., h, :], dim=-1)
            # 첫 시간에는 시나리오에 맞는 상태만 남기고, 남은 확률의 합을 1로 맞춘다.
            if h == 0 and first_allowed is not None:
                p = p * first_allowed.unsqueeze(1).to(p.dtype)
                p = p / p.sum(-1, keepdim=True).clamp(min=1e-12)
            st = (torch.cumsum(p, -1) < u[..., h : h + 1]).sum(-1).clamp(max=N_STATES - 1)
            path[..., h] = st
            if h + 1 < N_HOURS:
                prev[..., h + 1] = st
        return path

    @torch.no_grad()
    def first_probs(self, memory, memory_valid, s: torch.Tensor | None = None) -> torch.Tensor:
        """시나리오별 허용 상태에 확률이 얼마나 있는지 확인할 수 있도록 제약을 적용하기 전 첫 1시간의 상태 확률을 반환한다."""
        B = memory.shape[0]
        prev = torch.full((B, 1, 1), START, dtype=torch.long, device=memory.device)
        sb = None if s is None else s[:, :1]
        return torch.softmax(self.logits(memory, memory_valid, prev, sb)[:, 0, 0], dim=-1)


class TreatDecoder(nn.Module):
    """환자 이력, 이전 처치, 현재 시각까지의 상태를 바탕으로 매시간 진정제와 승압제의 사용 조합을 예측한다."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.prev_emb = nn.Embedding(N_TX + 1, d)
        self.state_emb = nn.Embedding(N_STATES + 1, d)
        self.layers = nn.ModuleList(ChainLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout) for _ in range(cfg.n_path_layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_TX))
        self.register_buffer("hours", torch.arange(1, N_HOURS + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("causal", torch.triu(torch.ones(N_HOURS, N_HOURS, dtype=torch.bool), 1), persistent=False)

    def logits(self, memory, memory_valid, prev: torch.Tensor, cur_state: torch.Tensor) -> torch.Tensor:
        """시간, 직전 처치, 해당 시간의 상태를 모아 각 시각의 처치 4개 범주에 대한 logits를 계산한다."""
        L = prev.shape[-1]
        x = self.time_enc(self.hours[:L]) + self.prev_emb(prev) + self.state_emb(cur_state)
        for layer in self.layers:
            x = layer(x, memory, memory_valid, self.causal[:L, :L])
        return self.head(x)

    @staticmethod
    def previous(tpath: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        """첫 예측에는 결정 직전의 처치를 주고, 이후 예측에는 한 시간 앞선 처치를 준다."""
        first = torch.where(t0 < 0, torch.full_like(t0, TX_UNKNOWN), t0).unsqueeze(-1)
        prev = torch.cat([first, tpath[..., :-1]], dim=-1)
        return torch.where(prev < 0, torch.full_like(prev, TX_UNKNOWN), prev)

    @staticmethod
    def _state_in(spath: torch.Tensor) -> torch.Tensor:
        return torch.where(spath < 0, torch.full_like(spath, UNKNOWN), spath)

    def log_prob(self, memory, memory_valid, tpath, t0, spath) -> tuple[torch.Tensor, torch.Tensor]:
        """관측 처치 경로의 log-likelihood와 평가한 시간 수를 계산한다. 상태나 처치가 미관측이거나 사망 상태인 시각은 제외한다."""
        prev = self.previous(tpath, t0)
        lp = F.log_softmax(self.logits(memory, memory_valid, prev.unsqueeze(1), self._state_in(spath).unsqueeze(1))[:, 0], dim=-1)
        ll = lp.gather(-1, tpath.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        free = (tpath >= 0) & (spath >= 0) & (spath != DEAD)
        return torch.where(free, ll, torch.zeros_like(ll)).sum(-1), free.sum(-1)

    @torch.no_grad()
    def sample(self, memory, memory_valid, u: torch.Tensor, t0: torch.Tensor, spath: torch.Tensor,
               fixed: torch.Tensor | None = None) -> torch.Tensor:
        """먼저 생성한 상태 경로를 바탕으로 처치를 한 시간씩 뽑는다.

        지정한 처치의 경과를 살펴보려면 fixed [B, 24]에 해당 범주를 넣는다. 값이 −1인 시각은 모델이 뽑는다.
        """
        B, n, _ = u.shape
        first = torch.where(t0 < 0, torch.full_like(t0, TX_UNKNOWN), t0)
        prev = torch.full((B, n, N_HOURS), TX_UNKNOWN, dtype=torch.long, device=u.device)
        prev[..., 0] = first.unsqueeze(1)
        cur = self._state_in(spath)
        out = torch.empty((B, n, N_HOURS), dtype=torch.long, device=u.device)
        for h in range(N_HOURS):
            p = torch.softmax(self.logits(memory, memory_valid, prev[..., : h + 1], cur[..., : h + 1])[..., h, :], dim=-1)
            st = (torch.cumsum(p, -1) < u[..., h : h + 1]).sum(-1).clamp(max=N_TX - 1)
            if fixed is not None:
                fh = fixed[:, h].unsqueeze(1).expand_as(st)
                st = torch.where(fh >= 0, fh, st)
            out[..., h] = st
            if h + 1 < N_HOURS:
                prev[..., h + 1] = st
        return torch.where(spath == DEAD, torch.full_like(out, -1), out)


# ----------------------------------------------------------------------------- 처치 채널 사슬
def _unknown_to_last(t: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """[..., K] 처치 값의 −1(모름)을 채널마다 '모름' 번호(채널 범주 수)로 바꾼다."""
    return torch.where(t < 0, sizes.expand_as(t), t)


class TherapyDecoder(nn.Module):
    """처치 여러 채널(FiO₂·환기기 설정·수액·승압제 용량·진정제·근이완제 등, data/therapy.py)을 매시간 생성한다.

    시간 사이는 TreatDecoder와 같은 인과 decoder이고, 한 시간 안의 채널은 정해진 순서로 앞 채널 값을 보고 뽑는다
    (채널 자기회귀). 그래서 FiO₂만 실제값으로 고정해도 같은 시간의 PEEP 등은 고정한 FiO₂를 보고 뽑힌다.
    입력 텐서: 처치 경로 [..., 24, K], t₀ 직전 처치 [..., K]. −1은 모름(평가에서 빼고, 입력에서는 '모름' 범주).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.sizes = tuple(int(c) for c in cfg.therapy_sizes)
        self.register_buffer("size_t", torch.tensor(self.sizes, dtype=torch.long), persistent=False)
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.prev_emb = nn.ModuleList(nn.Embedding(c + 1, d) for c in self.sizes)  # 직전 시간의 채널 값
        self.cur_emb = nn.ModuleList(nn.Embedding(c + 1, d) for c in self.sizes)  # 같은 시간의 앞 채널 값
        self.state_emb = nn.Embedding(N_STATES + 1, d)
        self.layers = nn.ModuleList(ChainLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout) for _ in range(cfg.n_path_layers))
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, c)) for c in self.sizes)
        self.register_buffer("hours", torch.arange(1, N_HOURS + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("causal", torch.triu(torch.ones(N_HOURS, N_HOURS, dtype=torch.bool), 1), persistent=False)

    def _embed(self, embs: nn.ModuleList, t: torch.Tensor, upto: int | None = None) -> torch.Tensor:
        t = _unknown_to_last(t, self.size_t)
        return sum(e(t[..., k]) for k, e in enumerate(embs) if upto is None or k < upto)

    def hidden(self, memory, memory_valid, prev: torch.Tensor, cur_state: torch.Tensor) -> torch.Tensor:
        """prev [B, n, L, K], cur_state [B, n, L] → 시각별 표현 [B, n, L, d]."""
        L = prev.shape[-2]
        x = self.time_enc(self.hours[:L]) + self._embed(self.prev_emb, prev) + self.state_emb(cur_state)
        for layer in self.layers:
            x = layer(x, memory, memory_valid, self.causal[:L, :L])
        return self.norm(x)

    def channel_logits(self, x: torch.Tensor, cur: torch.Tensor, k: int) -> torch.Tensor:
        """채널 k의 logits. cur [..., K]는 같은 시간의 채널 값(k보다 앞 채널만 쓴다)."""
        return self.heads[k](x + self._embed(self.cur_emb, cur, upto=k) if k else x)

    @staticmethod
    def previous(tpath: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        """첫 시간에는 t₀ 직전 처치, 이후에는 한 시간 앞 처치."""
        return torch.cat([t0.unsqueeze(-2), tpath[..., :-1, :]], dim=-2)

    def log_prob(self, memory, memory_valid, tpath, t0, spath) -> tuple[torch.Tensor, torch.Tensor]:
        """관측 처치 경로 [B, 24, K]의 log-likelihood와 평가한 항 수. 모름·사망·상태 모름 시각은 뺀다."""
        prev = self.previous(tpath, t0)
        x = self.hidden(memory, memory_valid, prev.unsqueeze(1), TreatDecoder._state_in(spath).unsqueeze(1))[:, 0]
        alive = (spath >= 0) & (spath != DEAD)
        ll = torch.zeros(tpath.shape[0], device=tpath.device, dtype=x.dtype)
        n = torch.zeros(tpath.shape[0], device=tpath.device, dtype=torch.long)
        for k in range(len(self.sizes)):
            lp = F.log_softmax(self.channel_logits(x, tpath, k), dim=-1)
            lk = lp.gather(-1, tpath[..., k].clamp(min=0).unsqueeze(-1)).squeeze(-1)
            free = alive & (tpath[..., k] >= 0)
            ll = ll + torch.where(free, lk, torch.zeros_like(lk)).sum(-1)
            n = n + free.sum(-1)
        return ll, n

    @torch.no_grad()
    def sample(self, memory, memory_valid, u: torch.Tensor, t0: torch.Tensor, spath: torch.Tensor,
               fixed: torch.Tensor | None = None) -> torch.Tensor:
        """u [B, n, 24, K] 균일 난수, spath [B, n, 24] → 처치 경로 [B, n, 24, K](사망 뒤 −1).
        fixed [B, 24, K]: 0 이상인 칸은 그 값으로 고정(실제 처치 등), −1인 칸은 모델이 뽑는다."""
        B, n = u.shape[:2]
        K = len(self.sizes)
        prev = torch.full((B, n, N_HOURS, K), -1, dtype=torch.long, device=u.device)
        prev[..., 0, :] = t0.unsqueeze(1)
        cur_state = TreatDecoder._state_in(spath)
        out = torch.empty((B, n, N_HOURS, K), dtype=torch.long, device=u.device)
        for h in range(N_HOURS):
            x = self.hidden(memory, memory_valid, prev[..., : h + 1, :], cur_state[..., : h + 1])[..., h, :]
            cur = torch.full((B, n, K), -1, dtype=torch.long, device=u.device)
            for k, size in enumerate(self.sizes):
                p = torch.softmax(self.channel_logits(x, cur, k), dim=-1)
                st = (torch.cumsum(p, -1) < u[..., h, k : k + 1]).sum(-1).clamp(max=size - 1)
                if fixed is not None:
                    fh = fixed[:, h, k].unsqueeze(1).expand_as(st)
                    st = torch.where(fh >= 0, fh, st)
                cur[..., k] = st
            out[..., h, :] = cur
            if h + 1 < N_HOURS:
                prev[..., h + 1, :] = cur
        return torch.where((spath == DEAD).unsqueeze(-1), torch.full_like(out, -1), out)


class TherapyCondition(nn.Module):
    """질의 시각(⌈t⌉시)의 처치 채널 값을 generator 조건 h에 더한다(채널별 임베딩의 합, 0으로 시작)."""

    def __init__(self, sizes, d: int):
        super().__init__()
        self.sizes = tuple(int(c) for c in sizes)
        self.register_buffer("size_t", torch.tensor(self.sizes, dtype=torch.long), persistent=False)
        self.embs = nn.ModuleList(nn.Embedding(c + 1, d) for c in self.sizes)
        for e in self.embs:
            nn.init.zeros_(e.weight)

    def forward(self, h: torch.Tensor, time: torch.Tensor, tpath: torch.Tensor) -> torch.Tensor:
        """h [N, Q, d], time [N, Q], tpath [N, 24, K]."""
        K = len(self.sizes)
        idx = hour_index(time).unsqueeze(-1).expand(*time.shape, K)
        t = _unknown_to_last(tpath.gather(1, idx), self.size_t)
        return h + sum(e(t[..., k]) for k, e in enumerate(self.embs))


class TherapyWindow(nn.Module):
    """질의 시각 k(⌈t⌉시)의 처치 표현 e [N, Q, d](therapy_film, re_v22). generator 조건 h와 따로 두어 FM mix velocity가
    층마다 FiLM으로 쓴다(models/fm.py MixVelocityField).

    - 지연: k, k−1, k−2시 처치(0시 이전은 t₀의 처치 treat0)를 시차별·채널별 임베딩으로 더한다. 수액·승압제처럼 효과가
      늦게 나타나는 처치를 위해서다.
    - 변화: k시 처치의 t₀ 대비 변화(범주 차 / (범주 수 − 1))와 둘 다 아는지 표시. 처치 수준은 이력에 이미 드러나므로
      결과를 바꾸는 정보는 대부분 변화 쪽이다.
    모르는 칸(−1)은 채널마다 따로 둔 '모름' 임베딩이고 변화는 0이다."""

    LAGS = 3

    def __init__(self, sizes, d: int):
        super().__init__()
        self.sizes = tuple(int(c) for c in sizes)
        K = len(self.sizes)
        self.register_buffer("size_t", torch.tensor(self.sizes, dtype=torch.long), persistent=False)
        self.register_buffer("span", torch.tensor([max(c - 1, 1) for c in self.sizes], dtype=torch.float32),
                             persistent=False)
        self.embs = nn.ModuleList(nn.ModuleList(nn.Embedding(c + 1, d) for c in self.sizes) for _ in range(self.LAGS))
        self.delta = nn.Linear(2 * K, d)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(d, d))

    def forward(self, time: torch.Tensor, tpath: torch.Tensor, treat0: torch.Tensor) -> torch.Tensor:
        """time [N, Q], tpath [N, 24, K], treat0 [N, K](−1 모름) → e [N, Q, d]."""
        P = torch.cat([treat0.unsqueeze(1), tpath], dim=1)  # [N, 25, K]: 0 = t₀, j = t₀ + j시
        K = P.shape[-1]
        j = hour_index(time) + 1  # [N, Q]
        e = 0.0
        cur = None
        for lag, embs in enumerate(self.embs):
            idx = (j - lag).clamp(min=0).unsqueeze(-1).expand(*j.shape, K)
            t = P.gather(1, idx)  # [N, Q, K]
            if lag == 0:
                cur = t
            tu = _unknown_to_last(t, self.size_t)
            e = e + sum(emb(tu[..., k]) for k, emb in enumerate(embs))
        base = treat0.unsqueeze(1).expand_as(cur)
        known = (cur >= 0) & (base >= 0)
        d = torch.where(known, (cur - base).to(self.span.dtype) / self.span, torch.zeros_like(self.span).expand_as(cur))
        e = e + self.delta(torch.cat([d, known.to(d.dtype)], dim=-1).to(self.delta.weight.dtype))
        return self.out(e)
