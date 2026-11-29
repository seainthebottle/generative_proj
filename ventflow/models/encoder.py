"""이력 인코더와 질의 조건부 표현(project_plan.md 5.1, 5.2의 1단계).

- 이력 인코더: [정적 공변량 토큰, 출력 변수별 anchor 토큰, 48시간 이력 토큰]을 Transformer
  encoder로 요약해 memory를 만든다. 2단계 분류기는 이 encode_history를 고정해서 같이 쓴다.
- 질의 decoder: 질의(시각, 출력 변수)마다 memory에 cross-attention해서 정규화 흐름의 조건 h_k를 만든다.
  질의 값 y는 보지 않는다(NF는 그래야 가역이고, FM은 목표 y가 조건으로 새지 않는다).
  - query_self_attn = True(예전 체크포인트): 질의끼리도 self-attention한다. 그러면 h_k가 같은 사례의 다른 질의,
    곧 "무엇이 언제 측정되는가"를 본다. 학습 자료에서 잦은 측정은 중증의 표시라, 모든 변수를 매시간 질의하는
    격자 생성에서 연속 값이 중증 쪽으로 치우쳤다(strategy_v4 격자 채점, 12–24h: lactate +1.2~1.8 mmol/L,
    pH −0.04~−0.06, GCS 운동 −0.3~−0.7, CRPS 최대 1.9배). 실제 사용에서는 미래 측정 시각을 모른다.
  - query_self_attn = False: 질의마다 독립으로 cross-attention + feed-forward만 한다. h_k는 자기 (시각, 변수)와
    이력만 본다. 질의 사이의 결합은 연속값 generator가 맡는다(NF는 SITA, FM은 mixing·상관 base noise).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .batch import ForecastBatch
from .config import ModelConfig


class TimeEncoding(nn.Module):
    """t₀ 이후 시각(h)의 Fourier 특성."""

    def __init__(self, d_model: int, horizon: float, n_freq: int = 8):
        super().__init__()
        self.horizon = horizon
        freqs = 2 * math.pi * torch.arange(1, n_freq + 1, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(2 * n_freq + 1, d_model)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        x = (t / self.horizon).unsqueeze(-1)
        ang = x * self.freqs
        return self.proj(torch.cat([x, torch.sin(ang), torch.cos(ang)], dim=-1))


def _safe_padding_mask(valid: torch.Tensor) -> torch.Tensor:
    """key_padding_mask(True = 무시)를 만든다. 실제 key가 하나도 없는 행은 첫 칸을 열어 NaN을 막는다."""
    pad = ~valid
    all_pad = pad.all(dim=-1, keepdim=True)
    first = torch.zeros_like(pad)
    first[..., 0] = True
    return pad & ~(all_pad & first)


class QueryCrossLayer(nn.Module):
    """pre-norm [memory cross-attention → feed-forward]. 질의끼리는 보지 않는다(query_self_attn = False)."""

    def __init__(self, d: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, memory_pad):
        a, _ = self.attn(self.n1(x), memory, memory, key_padding_mask=memory_pad, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.n2(x)))


class ConditionEncoder(nn.Module):
    TYPE_STATIC, TYPE_ANCHOR, TYPE_HIST = 0, 1, 2

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.hist_var_emb = nn.Embedding(cfg.n_hist_vars + 1, d, padding_idx=0)
        self.hist_value = nn.Linear(1, d)
        self.hist_feat = nn.Linear(cfg.n_hist_feats, d) if cfg.n_hist_feats > 0 else None

        self.static_base = nn.Parameter(torch.zeros(d))
        self.static_proj = nn.Linear(cfg.n_static, d) if cfg.n_static > 0 else None
        self.static_cat = nn.ModuleList(nn.Embedding(c, d) for c in cfg.static_cat_cardinalities)
        self.strategy_emb = nn.Embedding(cfg.n_strategies, d) if cfg.n_strategies > 0 else None
        # 전략 "모름"(classifier-free guidance의 무조건 쪽). cfg_drop > 0인 전략 조건 모델에만 둔다
        self.strategy_null = (nn.Parameter(torch.zeros(d))
                              if cfg.n_strategies > 0 and getattr(cfg, "cfg_drop", 0.0) > 0 else None)

        self.anchor_var_emb = nn.Embedding(cfg.n_out_vars, d)
        self.anchor_proj = nn.Linear(3, d)
        self.type_emb = nn.Embedding(3, d)

        enc_layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, cfg.dim_ff, cfg.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, cfg.n_enc_layers, enable_nested_tensor=False
        )
        self.memory_norm = nn.LayerNorm(d)

        self.query_var_emb = nn.Embedding(cfg.n_out_vars, d)
        self.time_enc = TimeEncoding(d, cfg.horizon_hours)
        if cfg.query_self_attn:
            dec_layer = nn.TransformerDecoderLayer(
                d, cfg.n_heads, cfg.dim_ff, cfg.dropout, batch_first=True, norm_first=True
            )
            self.decoder = nn.TransformerDecoder(dec_layer, cfg.n_dec_layers)
        else:
            self.decoder = nn.ModuleList(
                QueryCrossLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout) for _ in range(cfg.n_dec_layers)
            )
        self.out_norm = nn.LayerNorm(d)

    def encode_history(self, batch: ForecastBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """memory [B, 1 + V_out + H, d]와 유효 표시 [B, 1 + V_out + H]를 돌려준다."""
        B = batch.batch_size
        device = batch.query_time.device
        d = self.cfg.d_model

        static = self.static_base.expand(B, d)
        if self.static_proj is not None:
            static = static + self.static_proj(batch.static)
        for j, emb in enumerate(self.static_cat):
            static = static + emb(batch.static_cat[:, j])
        if self.strategy_emb is not None:
            unknown = batch.strategy < 0
            if unknown.any() and self.strategy_null is None:
                raise ValueError("전략 조건 모델에는 strategy(0/1)가 필요합니다.")
            e = self.strategy_emb(batch.strategy.clamp(min=0))
            if self.strategy_null is not None:
                e = torch.where(unknown.unsqueeze(-1), self.strategy_null.expand_as(e), e)
            static = static + e
        static = (static + self.type_emb.weight[self.TYPE_STATIC]).unsqueeze(1)

        var_ids = torch.arange(self.cfg.n_out_vars, device=device)
        anchor = self.anchor_var_emb(var_ids).unsqueeze(0) + self.anchor_proj(batch.anchor)
        anchor = anchor + self.type_emb.weight[self.TYPE_ANCHOR]

        hist = self.hist_var_emb(batch.hist_var) + self.hist_value(batch.hist_value.unsqueeze(-1))
        if self.hist_feat is not None:
            hist = hist + self.hist_feat(batch.hist_feat)
        hist = hist + self.type_emb.weight[self.TYPE_HIST]

        tokens = torch.cat([static, anchor, hist], dim=1)
        valid = torch.cat(
            [
                torch.ones(B, 1 + self.cfg.n_out_vars, dtype=torch.bool, device=device),
                batch.hist_mask,
            ],
            dim=1,
        )
        memory = self.encoder(tokens, src_key_padding_mask=~valid)
        return self.memory_norm(memory), valid

    def condition_queries(
        self,
        memory: torch.Tensor,
        memory_valid: torch.Tensor,
        query_time: torch.Tensor,
        query_var: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        """질의별 조건 h [B, Q, d]."""
        q = self.query_var_emb(query_var) + self.time_enc(query_time)
        if not self.cfg.query_self_attn:
            for layer in self.decoder:
                q = layer(q, memory, ~memory_valid)
            return self.out_norm(q)
        h = self.decoder(
            q,
            memory,
            tgt_key_padding_mask=_safe_padding_mask(query_mask),
            memory_key_padding_mask=~memory_valid,
        )
        return self.out_norm(h)
