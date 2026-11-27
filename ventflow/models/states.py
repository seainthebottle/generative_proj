"""support_state·death의 시간별 이산 상태 사슬(project_plan.md 4.4, 5.2).

흐름으로 범주를 내면(연속값 + dequantization 뒤 반올림) 두 가지가 함께 생긴다.
- 폭이 넓으면 이웃 범주로 질량이 샌다(폭 1에서 death가 매시간 4%).
- 폭이 좁으면 먼 범주로의 드문 전이(저유량 산소 1 → 침습 환기 4, 생존 → 사망)를 거의 내지 않고,
  4에서 1로 가는 경로의 중간값이 3(NIV)으로 반올림된다(strategy_v2: 재삽관 0.5% 대 관측 10.5%,
  유지 24h NIV 17% 대 관측 0.15%).
그래서 두 변수를 합친 6상태(0..4 support_state, 5 사망)를 시간별 범주 분포로 직접 낸다.

    p(S_1..S_24 | H, a) = Π_h p(S_h | S_<h, H, a)

- 사망(5)은 흡수 상태다. 직전이 사망이면 다음도 사망으로 고정한다(4.4의 사망 단조가 구조로 성립).
- S_0은 침습 환기(4)다(코호트 정의, anchor와 같다).
- 모르는 시각(퇴실 뒤 등, -1)은 손실에서 빼고, 다음 시각의 입력으로는 "모름" 토큰을 넣는다.
- 연속 변수 흐름은 PathConditioner로 경로를 조건으로 받는다: p(Y_연속 | S, H, a).
  학습은 관측 경로(teacher forcing), 생성은 사슬에서 뽑은 경로다.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .encoder import ProFITiConfig, TimeEncoding, _safe_padding_mask

N_HOURS = 24
N_STATES = 6  # 0..4 support_state, 5 사망
DEAD = 5
UNKNOWN = 6  # 입력 전용
START = 4  # t₀ 직전 상태
# 처치 사슬(strategy_v9): 시간별 진정제·승압제 on/off의 결합 범주 = 진정제 + 2·승압제
N_TX = 4  # 0 없음, 1 진정제만, 2 승압제만, 3 둘 다
TX_UNKNOWN = 4  # 입력 전용


def hour_index(t: torch.Tensor) -> torch.Tensor:
    """질의 시각 t(h) → 경로 위치(0..23). (h−1, h]의 상태는 h시 상태로 본다(4.4의 ⌈t⌉ 규칙)."""
    return (torch.ceil(t).clamp(1, N_HOURS) - 1).long()


def carry_alive(path: torch.Tensor) -> torch.Tensor:
    """사망 뒤 시각의 support_state 자리에 마지막 생존 상태를 채운다(사후 처리에서 어차피 지운다)."""
    out = path.clone()
    carry = torch.full_like(path[:, 0], START)
    for h in range(path.shape[1]):
        alive = (path[:, h] >= 0) & (path[:, h] != DEAD)
        carry = torch.where(alive, path[:, h], carry)
        out[:, h] = carry
    return out


class CrossBlock(nn.Module):
    """pre-norm cross-attention + feed-forward. 질의끼리의 self-attention은 없다(긴 질의 집합의 메모리)."""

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
    def __init__(self, cfg: ProFITiConfig):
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
        """시각별 문맥 [B, 24, d]. 경로와 무관하므로 사례당 한 번 계산한다."""
        q = self.time_enc(self.hours).unsqueeze(0).expand(memory.shape[0], -1, -1)
        return self.ctx(q, memory, memory_valid)

    @staticmethod
    def previous(path: torch.Tensor) -> torch.Tensor:
        """시각 h의 입력 = S_{h−1}. 첫 시각은 START, 모르는 칸은 UNKNOWN."""
        prev = torch.cat([torch.full_like(path[:, :1], START), path[:, :-1]], dim=1)
        return torch.where(prev < 0, torch.full_like(prev, UNKNOWN), prev)

    def logits(self, ctx: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """[N, L, 6]. ctx [N, L, d], prev [N, L]. L ≤ 24(앞에서부터)."""
        L = prev.shape[1]
        x = self.chain(ctx[:, :L] + self.prev_emb(prev), mask=self.causal[:L, :L])
        lg = self.head(x)
        forced = torch.full_like(lg, -1e9)
        forced[..., DEAD] = 0.0
        return torch.where((prev == DEAD).unsqueeze(-1), forced, lg)  # 사망은 흡수 상태

    def log_prob(self, ctx: torch.Tensor, path: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """사례별 Σ log p(S_h | S_<h) [B]와 손실에 들어간 시각 수 [B](모르는 칸, 사망 뒤 고정 칸 제외)."""
        prev = self.previous(path)
        lp = F.log_softmax(self.logits(ctx, prev), dim=-1)
        ll = lp.gather(-1, path.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        free = (path >= 0) & (prev != DEAD)
        return torch.where(free, ll, torch.zeros_like(ll)).sum(-1), free.sum(-1)

    @torch.no_grad()
    def sample(self, ctx: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """경로 [N, 24]. u [N, 24]는 균일 난수(역CDF 추출, 장치와 무관하게 재현된다)."""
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
        """주어진 경로에서 시각별 다음 상태 분포 [N, 24, 6](점검용)."""
        return torch.softmax(self.logits(ctx, self.previous(path)), dim=-1)


class AbruptEmbed(nn.Module):
    """급변 점수 s → d차원. 모르는 값(NaN)은 학습되는 "모름" 벡터."""

    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(1, d)
        self.unk = nn.Parameter(torch.zeros(d))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        known = torch.isfinite(s)
        e = self.lin(torch.nan_to_num(s).unsqueeze(-1))
        return torch.where(known.unsqueeze(-1), e, self.unk.expand_as(e))


class AbruptFiLM(nn.Module):
    """급변 점수 s와 질의 시각 t로 흐름 조건 h를 조절한다: h·(1 + γ) + β, (γ, β) = MLP([s 임베딩, 시각 인코딩]).

    마지막 층을 0으로 시작해 처음에는 h를 그대로 둔다. 시각을 함께 받으므로 발관 직후 몇 시간에만 크게
    작용하는 것을 배울 수 있고, 곱(γ)이 h 안의 변수 정보와 섞여 변수마다 다른 크기·흔들림을 낼 수 있다.
    """

    def __init__(self, d: int, horizon: float):
        super().__init__()
        self.s_emb = AbruptEmbed(d)
        self.time_enc = TimeEncoding(d, horizon)
        self.net = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, time: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """h [N, Q, d], time [N, Q], s [N](NaN = 모름) → [N, Q, d]."""
        e = self.s_emb(s).unsqueeze(1).expand(-1, h.shape[1], -1)
        gamma, beta = self.net(torch.cat([e, self.time_enc(time)], dim=-1)).chunk(2, dim=-1)
        return h * (1 + gamma) + beta


class VarAbruptFiLM(nn.Module):
    """변수·시각·직전 anchor·전략·분류기 특성을 모두 반영하는 강화 급변 FiLM 변조.

    s의 비선형 부호/크기 특성 [s, |s|, ReLU(s), ReLU(-s)]을 함께 넣어 평탄한 경과(s < 0)와 급격한
    이탈/악화(s > 0)가 출력 변수별·시간대별로 비대칭적인 평균 이동(β)과 변동 폭 증폭(γ)을 직접 만들게 한다.
    """

    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        d = cfg.d_model
        self.n_out_vars = cfg.n_out_vars
        self.s_nonlinear = nn.Linear(4, d)
        self.s_unk = nn.Parameter(torch.zeros(d))
        self.var_emb = nn.Embedding(cfg.n_out_vars, d)
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.anc_proj = nn.Linear(3, d)
        self.strat_emb = nn.Embedding(3, d)
        c_dim = int(getattr(cfg, "clf_cond_dim", 0))
        self.clf_proj = nn.Linear(c_dim, d) if c_dim > 0 else None
        self.net = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _s_vec(self, s: torch.Tensor | None, N: int, device, dtype) -> torch.Tensor:
        if s is None:
            return self.s_unk.to(dtype=dtype).unsqueeze(0).expand(N, -1)
        known = torch.isfinite(s)
        sv = torch.nan_to_num(s, nan=0.0).to(dtype=dtype)
        feat4 = torch.stack([sv, sv.abs(), F.relu(sv), F.relu(-sv)], dim=-1)
        e = self.s_nonlinear(feat4)
        return torch.where(known.unsqueeze(-1), e, self.s_unk.to(dtype=dtype).expand_as(e))

    def forward(
        self,
        h: torch.Tensor,
        time: torch.Tensor,
        s: torch.Tensor | None,
        var: torch.Tensor | None = None,
        anchor: torch.Tensor | None = None,
        strategy: torch.Tensor | None = None,
        clf_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, Q, d = h.shape
        ctx = self._s_vec(s, N, h.device, h.dtype)
        if strategy is not None:
            st = torch.where(strategy < 0, torch.full_like(strategy, 2), strategy.clamp(0, 1))
            ctx = ctx + self.strat_emb(st)
        if self.clf_proj is not None and clf_feat is not None and clf_feat.numel() > 0:
            ctx = ctx + self.clf_proj(clf_feat.to(h.dtype))
        ctx_q = ctx.unsqueeze(1).expand(-1, Q, -1)

        vq = self.time_enc(time)
        if var is not None:
            vc = var.clamp(0, self.n_out_vars - 1)
            vq = vq + self.var_emb(vc)
            if anchor is not None:
                anc_q = anchor.gather(1, vc.unsqueeze(-1).expand(-1, -1, 3))
                vq = vq + self.anc_proj(anc_q.to(h.dtype))

        gamma, beta = self.net(torch.cat([h, ctx_q, vq], dim=-1)).chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta


class PathConditioner(nn.Module):
    """흐름 조건 h에 상태 경로를 넣는다. 질의 시각의 상태 임베딩 + 경로 토큰(24개)에 cross-attention.
    abrupt_film / abrupt_var_film이면 마지막에 급변 점수 FiLM을 더 건다."""

    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        d = cfg.d_model
        self.cur = nn.Embedding(N_STATES + 1, d)
        self.tok = nn.Embedding(N_STATES + 1, d)
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.block = CrossBlock(d, cfg.n_heads, cfg.dim_ff, cfg.dropout)
        self.norm = nn.LayerNorm(d)
        self.s_emb = AbruptEmbed(d) if getattr(cfg, "abrupt_cond", False) else None
        self.var_film = VarAbruptFiLM(cfg) if getattr(cfg, "abrupt_var_film", False) else None
        self.film = (
            AbruptFiLM(d, cfg.horizon_hours)
            if getattr(cfg, "abrupt_film", False) and self.var_film is None
            else None
        )
        c_dim = int(getattr(cfg, "clf_cond_dim", 0))
        self.clf_proj = nn.Linear(c_dim, d) if c_dim > 0 else None
        self.register_buffer("hours", torch.arange(1, N_HOURS + 1, dtype=torch.float32), persistent=False)

    def forward(
        self,
        h: torch.Tensor,
        time: torch.Tensor,
        path: torch.Tensor,
        s: torch.Tensor | None = None,
        var: torch.Tensor | None = None,
        anchor: torch.Tensor | None = None,
        strategy: torch.Tensor | None = None,
        clf_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """h [N, Q, d], time [N, Q], path [N, 24](-1 = 모름), s [N] 급변 점수 → [N, Q, d]."""
        p = torch.where(path < 0, torch.full_like(path, UNKNOWN), path)
        x = h + self.cur(p.gather(1, hour_index(time)))
        if self.s_emb is not None and s is not None:
            x = x + self.s_emb(s).unsqueeze(1)
        if self.clf_proj is not None and clf_feat is not None and clf_feat.numel() > 0:
            x = x + self.clf_proj(clf_feat.to(h.dtype)).unsqueeze(1)
        tok = self.tok(p) + self.time_enc(self.hours)
        out = self.norm(self.block(x, tok, path >= 0))
        if self.var_film is not None:
            out = self.var_film(out, time, s, var=var, anchor=anchor, strategy=strategy, clf_feat=clf_feat)
        elif self.film is not None and s is not None:
            out = self.film(out, time, s)
        return out


# ----------------------------------------------------------------------------- decoder 사슬(v4)
class ChainLayer(nn.Module):
    """pre-norm [인과 self-attention(표본 안) → 이력 cross-attention → feed-forward].

    x [B, n, L, d]: 사례 B개 × 표본 n개 × 시각 L. self-attention은 표본마다 따로 하고, cross-attention은
    사례의 memory 하나를 그 사례의 모든 표본·시각이 함께 본다(memory를 표본 수만큼 복사하지 않는다).
    """

    def __init__(self, d: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, mem_valid, causal):
        B, n, L, d = x.shape
        y = self.n1(x).reshape(B * n, L, d)
        a, _ = self.self_attn(y, y, y, attn_mask=causal, need_weights=False)
        x = x + self.drop(a).reshape(B, n, L, d)
        z = self.n2(x).reshape(B, n * L, d)
        c, _ = self.cross_attn(z, mem, mem, key_padding_mask=_safe_padding_mask(mem_valid), need_weights=False)
        x = x + self.drop(c).reshape(B, n, L, d)
        return x + self.drop(self.ff(self.n3(x)))


class StateDecoder(nn.Module):
    """p(S_h | S_<h, H, a)를 층마다 이력 memory를 다시 읽는 인과 decoder로 낸다(path_arch = "decoder").

    StatePathModel(path_arch = "ctx")은 시각별 문맥을 cross-attention 한 층으로 한 번만 만들어, 첫 epoch 뒤
    거의 집단 전이율만 배웠다(strategy_v3: 검증 상태 NLL 0.147 → 최저 0.1395, 범주 Brier skill 0.06–0.14,
    흐름으로 낸 strategy_v2는 0.18–0.38). 이 decoder는 v2의 support_state 질의가 받던 것과 같은 깊이로 이력을 읽는다.
    """

    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        d = cfg.d_model
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        self.prev_emb = nn.Embedding(N_STATES + 1, d)
        self.layers = nn.ModuleList(ChainLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout) for _ in range(cfg.n_path_layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_STATES))
        self.strategy_heads = bool(getattr(cfg, "strategy_heads", False))
        if self.strategy_heads:
            self.strat_emb = nn.Embedding(3, d)
            self.head_ext = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_STATES))
        else:
            self.strat_emb = self.head_ext = None
        self.clf_dim = int(getattr(cfg, "clf_cond_dim", 0))
        if self.clf_dim > 0:
            self.clf_proj = nn.Sequential(nn.Linear(self.clf_dim, d), nn.GELU(), nn.Linear(d, d))
            n_out_heads = 2 * N_STATES if self.strategy_heads else N_STATES
            self.clf_skip = nn.Linear(self.clf_dim, n_out_heads)
            nn.init.zeros_(self.clf_skip.weight)
            nn.init.zeros_(self.clf_skip.bias)
        else:
            self.clf_proj = self.clf_skip = None
        self.uses_ext_clf = int(getattr(cfg, "abrupt_clf_bins", 0)) > 0
        if getattr(cfg, "abrupt_cond", False):
            self.s_emb = AbruptEmbed(d)
            self.pre_dim = int(getattr(cfg, "abrupt_pre_dim", 0))
            if self.uses_ext_clf:
                self.abrupt_norm = self.abrupt_head = None
            elif self.pre_dim:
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

    def abrupt_dist(
        self,
        memory: torch.Tensor,
        pre: torch.Tensor | None = None,
        clf_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """급변 점수 예측 분포: 평균 [B], 표준편차 [B]. 외부 분포형 분류기 모드면 clf_feat[:, 0:2]를 돌려준다."""
        if self.uses_ext_clf:
            if clf_feat is None or clf_feat.shape[-1] < 2:
                raise ValueError("분포형 급변 분류기 모델에는 batch.clf_feat가 필요합니다.")
            return clf_feat[:, 0], clf_feat[:, 1].clamp(min=1e-3)
        x = memory[:, 0]
        if self.pre_dim:
            x = self.abrupt_norm(x)
            if pre is None or pre.shape[-1] != self.pre_dim:
                raise ValueError(f"이 모델의 급변 점수 예측기에는 batch.abrupt_pre [B, {self.pre_dim}]가 필요합니다.")
            x = torch.cat([x, pre.to(x.dtype)], dim=-1)
        out = self.abrupt_head(x)
        return out[:, 0], torch.exp(out[:, 1].clamp(-4, 2))

    def logits(
        self,
        memory,
        memory_valid,
        prev: torch.Tensor,
        s: torch.Tensor | None = None,
        strategy: torch.Tensor | None = None,
        clf_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """prev [B, n, L], s [B, n] 급변 점수(없으면 무시) → [B, n, L, 6]."""
        L = prev.shape[-1]
        x = self.time_enc(self.hours[:L]) + self.prev_emb(prev)
        if self.s_emb is not None and s is not None:
            x = x + self.s_emb(s).unsqueeze(2)
        if self.strat_emb is not None and strategy is not None:
            st = torch.where(strategy < 0, torch.full_like(strategy, 2), strategy.clamp(0, 1))
            x = x + self.strat_emb(st)[:, None, None, :]
        if self.clf_proj is not None and clf_feat is not None and clf_feat.numel() > 0:
            x = x + self.clf_proj(clf_feat.to(x.dtype))[:, None, None, :]
        for layer in self.layers:
            x = layer(x, memory, memory_valid, self.causal[:L, :L])
        if self.head_ext is not None and strategy is not None:
            lg_mnt = self.head(x)
            lg_ext = self.head_ext(x)
            is_ext = (strategy == 0)[:, None, None, None]
            lg = torch.where(is_ext, lg_ext, lg_mnt)
        else:
            lg = self.head(x)
        if self.clf_skip is not None and clf_feat is not None and clf_feat.numel() > 0:
            sk = self.clf_skip(clf_feat.to(lg.dtype))
            if self.strategy_heads and strategy is not None:
                sk_ext, sk_mnt = sk.chunk(2, dim=-1)
                sk = torch.where((strategy == 0).unsqueeze(-1), sk_ext, sk_mnt)
            lg = lg + sk[:, None, None, :]
        forced = torch.full_like(lg, -1e9)
        forced[..., DEAD] = 0.0
        return torch.where((prev == DEAD).unsqueeze(-1), forced, lg)

    def log_prob(
        self,
        memory,
        memory_valid,
        path: torch.Tensor,
        s: torch.Tensor | None = None,
        strategy: torch.Tensor | None = None,
        clf_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev = StatePathModel.previous(path)
        lp = F.log_softmax(
            self.logits(
                memory, memory_valid, prev.unsqueeze(1),
                None if s is None else s.unsqueeze(1),
                strategy=strategy, clf_feat=clf_feat,
            )[:, 0],
            dim=-1,
        )
        ll = lp.gather(-1, path.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        free = (path >= 0) & (prev != DEAD)
        return torch.where(free, ll, torch.zeros_like(ll)).sum(-1), free.sum(-1)

    @torch.no_grad()
    def sample(
        self,
        memory,
        memory_valid,
        u: torch.Tensor,
        s: torch.Tensor | None = None,
        first_allowed: torch.Tensor | None = None,
        strategy: torch.Tensor | None = None,
        clf_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """u [B, n, 24] 균일 난수, s [B, n] 급변 점수 → 경로 [B, n, 24].

        first_allowed [B, 6] bool: 주면 첫 시각(+1h) 상태를 이 집합으로 제한해 다시 정규화한다."""
        B, n, _ = u.shape
        prev = torch.full((B, n, N_HOURS), UNKNOWN, dtype=torch.long, device=u.device)
        prev[..., 0] = START
        path = torch.empty((B, n, N_HOURS), dtype=torch.long, device=u.device)
        for h in range(N_HOURS):
            p = torch.softmax(
                self.logits(memory, memory_valid, prev[..., : h + 1], s, strategy=strategy, clf_feat=clf_feat)[..., h, :],
                dim=-1,
            )
            if h == 0 and first_allowed is not None:
                p = p * first_allowed.unsqueeze(1).to(p.dtype)
                p = p / p.sum(-1, keepdim=True).clamp(min=1e-12)
            st = (torch.cumsum(p, -1) < u[..., h : h + 1]).sum(-1).clamp(max=N_STATES - 1)
            path[..., h] = st
            if h + 1 < N_HOURS:
                prev[..., h + 1] = st
        return path

    @torch.no_grad()
    def first_probs(
        self,
        memory,
        memory_valid,
        s: torch.Tensor | None = None,
        strategy: torch.Tensor | None = None,
        clf_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """첫 시각(+1h) 상태 분포 [B, 6]. 상태 제약 조건화에서 p(S_1 ∈ 집합 | H)(전략의 확률) 진단에 쓴다."""
        B = memory.shape[0]
        prev = torch.full((B, 1, 1), START, dtype=torch.long, device=memory.device)
        sb = None if s is None else s[:, :1]
        return torch.softmax(
            self.logits(memory, memory_valid, prev, sb, strategy=strategy, clf_feat=clf_feat)[:, 0, 0], dim=-1
        )


class TreatDecoder(nn.Module):
    """처치 사슬 p(T_h | T_<h, S, H, a): 시간별 처치 범주(진정제 + 2·승압제)를 인과 decoder로 낸다(strategy_v9).

    시각 h의 입력은 시각 임베딩 + 직전 처치(h = 1이면 t₀ 직전 1시간 창의 처치, 이력) + 그 시각의 상태 S_h다.
    상태 경로를 먼저 뽑고 그 경로를 조건으로 처치 경로를 뽑는다. 층마다 이력 memory를 다시 읽는다(StateDecoder와 같은 층).
    사망 뒤와 관측 끝 뒤(상태 −1) 시각은 학습에서 뺀다.
    """

    def __init__(self, cfg: ProFITiConfig):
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
        """prev [B, n, L](0..3, 4 모름), cur_state [B, n, L](0..5, 6 모름) → [B, n, L, 4]."""
        L = prev.shape[-1]
        x = self.time_enc(self.hours[:L]) + self.prev_emb(prev) + self.state_emb(cur_state)
        for layer in self.layers:
            x = layer(x, memory, memory_valid, self.causal[:L, :L])
        return self.head(x)

    @staticmethod
    def previous(tpath: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        """[..., 24] 처치 경로, t0 [...] t₀ 직전 창의 처치 → 시각별 직전 처치(모름 4)."""
        first = torch.where(t0 < 0, torch.full_like(t0, TX_UNKNOWN), t0).unsqueeze(-1)
        prev = torch.cat([first, tpath[..., :-1]], dim=-1)
        return torch.where(prev < 0, torch.full_like(prev, TX_UNKNOWN), prev)

    @staticmethod
    def _state_in(spath: torch.Tensor) -> torch.Tensor:
        return torch.where(spath < 0, torch.full_like(spath, UNKNOWN), spath)

    def log_prob(self, memory, memory_valid, tpath, t0, spath) -> tuple[torch.Tensor, torch.Tensor]:
        """tpath [B, 24](−1 모름), t0 [B], spath [B, 24] → 사례별 로그우도 [B], 항 수 [B]."""
        prev = self.previous(tpath, t0)
        lp = F.log_softmax(self.logits(memory, memory_valid, prev.unsqueeze(1), self._state_in(spath).unsqueeze(1))[:, 0], dim=-1)
        ll = lp.gather(-1, tpath.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        free = (tpath >= 0) & (spath >= 0) & (spath != DEAD)
        return torch.where(free, ll, torch.zeros_like(ll)).sum(-1), free.sum(-1)

    @torch.no_grad()
    def sample(self, memory, memory_valid, u: torch.Tensor, t0: torch.Tensor, spath: torch.Tensor,
               fixed: torch.Tensor | None = None) -> torch.Tensor:
        """u [B, n, 24] 균일 난수, t0 [B], spath [B, n, 24] → 처치 경로 [B, n, 24](사망 뒤 −1).

        fixed [B, 24](−1 = 자유): 주면 그 시각의 처치를 그 값으로 둔다(처치를 지정한 생성, 해석은 보고서 한계 참고)."""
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
