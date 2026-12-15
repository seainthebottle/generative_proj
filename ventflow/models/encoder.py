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
    """[상목] Fourier feature로 positional encoding을 하는 클래스. 
    t/horizon을 2π로 늘려서 sin/cos를 만들고, 선형 변환으로 d_model 차원으로 만든다."""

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
    """예측할 변수와 시각에 맞춰 환자 이력에서 필요한 정보를 모아 질의 벡터를 갱신한다.

    Cross-attention은 각 질의에 관련성이 높다고 모델이 판단한 이력 정보에 더 큰 가중치를 준다.
    각 질의는 환자 이력을 독립적으로 읽으므로, 다른 질의를 함께 요청해도 해당 질의가 참고하는 정보는 같다.
    """

    def __init__(self, d: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, memory_pad):
        # 정규화한 질의로 인코딩된 환자 이력에서 관련 정보를 읽고 패딩 토큰은 건너뛴다.
        a, _ = self.attn(self.n1(x), memory, memory, key_padding_mask=memory_pad, need_weights=False)
        # 예측할 변수와 시각이 담긴 기존 질의 벡터에 이력에서 읽은 정보를 더한다.
        x = x + self.drop(a)
        # 이력을 반영한 질의 벡터에 Feed-forward의 변환 결과를 더해 다음 층에 넘긴다.
        return x + self.drop(self.ff(self.n2(x)))


class HistoryGraphLayer(nn.Module):
    """Aggregate measurement edges at their time and variable nodes, then update edges."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.norm = nn.LayerNorm(d)
        self.gates = nn.Linear(d, 2)
        self.update = nn.Sequential(nn.Linear(3 * d, cfg.dim_ff), nn.GELU(),
                                    nn.Dropout(cfg.dropout), nn.Linear(cfg.dim_ff, d))

    @staticmethod
    def aggregate(edges, weights, ids, size):
        index = ids.unsqueeze(-1).expand_as(edges)
        total = edges.new_zeros(edges.shape[0], size, edges.shape[-1])
        total.scatter_add_(1, index, edges * weights.unsqueeze(-1))
        mass = weights.new_zeros(weights.shape[0], size).scatter_add_(1, ids, weights)
        return (total / mass.clamp_min(1e-6).unsqueeze(-1)).gather(1, index)

    def forward(self, edges, time_ids, variables, valid, n_variables):
        h = self.norm(edges).masked_fill(~valid.unsqueeze(-1), 0)
        time_weight, var_weight = (self.gates(h).sigmoid() * valid.unsqueeze(-1)).unbind(dim=-1)
        temporal = self.aggregate(h, time_weight, time_ids, h.shape[1])
        channel = self.aggregate(h, var_weight, variables, n_variables)
        return edges + self.update(torch.cat([h, temporal, channel], dim=-1))


class ConditionEncoder(nn.Module):
    TYPE_STATIC, TYPE_ANCHOR, TYPE_HIST = 0, 1, 2

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.hist_var_emb = nn.Embedding(cfg.n_hist_vars + 1, d, padding_idx=0)
        self.hist_value = nn.Linear(1, d)
        self.hist_feat = nn.Linear(cfg.n_hist_feats, d) if cfg.n_hist_feats > 0 else None
        # 경과 시간 Fourier encoding(cfg.hist_time_enc). hist_feat의 첫 열이 log1p(경과 h)이므로 그 열이 있어야 한다.
        self.hist_time = None
        if getattr(cfg, "hist_time_enc", False):
            if cfg.n_hist_feats < 1:
                raise ValueError("hist_time_enc에는 이력 경과 시간 특성(n_hist_feats ≥ 1)이 필요합니다.")
            self.hist_time = TimeEncoding(d, horizon=24.0)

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

        if cfg.history_encoder == "transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d, cfg.n_heads, cfg.dim_ff, cfg.dropout, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(enc_layer, cfg.n_enc_layers, enable_nested_tensor=False)
        elif cfg.history_encoder == "grafiti":
            if cfg.n_hist_feats < 1 or cfg.query_self_attn:
                raise ValueError("GraFITi 이력에는 측정 시각 특성과 독립 미래 질의가 필요합니다.")
            self.encoder = nn.ModuleList(HistoryGraphLayer(cfg) for _ in range(cfg.n_enc_layers))
        else:
            raise ValueError(f"history_encoder: {cfg.history_encoder}")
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
        """미래 예측에서 기존 환자 기록을 참조할 수 있도록 환자 특성, 변수별 마지막 관측, 과거 측정 기록을 함께 인코딩한다.

        Memory는 예측 질의와 상태·처치 decoder가 cross-attention으로 읽는 환자 이력 표현이다.
        Memory의 모양은 [B, 1 + V_out + H, d]이며, 함께 반환하는 valid는 실제로 읽을 수 있는 토큰을 표시한다.
        """
        B = batch.batch_size
        device = batch.query_time.device
        d = self.cfg.d_model

        # [상목] 이후의 예측에 공통으로 쓰이는 환자 특성(나이, 성별, ICU 입실 경과 시간 등)을 사례당 하나의 토큰(static)에 모은다.
        static = self.static_base.expand(B, d)
        if self.static_proj is not None:
            static = static + self.static_proj(batch.static)
        for j, emb in enumerate(self.static_cat):
            static = static + emb(batch.static_cat[:, j])
        # 전략 조건 모델은 이 토큰에 발관·유지 전략을 넣어 같은 환자 이력으로 두 시나리오를 예측할 수 있게 한다.
        if self.strategy_emb is not None:
            unknown = batch.strategy < 0
            if unknown.any() and self.strategy_null is None:
                raise ValueError("전략 조건 모델에는 strategy(0/1)가 필요합니다.")
            e = self.strategy_emb(batch.strategy.clamp(min=0))
            if self.strategy_null is not None:
                e = torch.where(unknown.unsqueeze(-1), self.strategy_null.expand_as(e), e)
            static = static + e
        static = (static + self.type_emb.weight[self.TYPE_STATIC]).unsqueeze(1)

        # 각 예측 변수의 마지막 관측값과 관측 시점의 경과 시간을 바로 참조할 수 있도록 변수별 anchor를 만든다.
        var_ids = torch.arange(self.cfg.n_out_vars, device=device)
        anchor = self.anchor_var_emb(var_ids).unsqueeze(0) + self.anchor_proj(batch.anchor)
        anchor = anchor + self.type_emb.weight[self.TYPE_ANCHOR]

        # 마지막 관측에 이르기까지의 변화를 읽을 수 있도록 과거 측정마다 변수와 값, 추가 이력 특성을 하나의 토큰에 담는다.
        hist = self.hist_var_emb(batch.hist_var) + self.hist_value(batch.hist_value.unsqueeze(-1))
        if self.hist_feat is not None:
            hist = hist + self.hist_feat(batch.hist_feat)
        if self.hist_time is not None:
            # 몇 시간 전 측정인지를 sin/cos(2πn·경과/24h)로 더한다. 순서 번호가 아니라 실제 시간이라 불규칙 간격에 맞다.
            hist = hist + self.hist_time(torch.expm1(batch.hist_feat[..., 0]))
        hist = hist + self.type_emb.weight[self.TYPE_HIST]
        if self.cfg.history_encoder == "grafiti":
            # 측정 시각이 같은 이력만 같은 시간 노드를 공유한다. 미래 질의는 그래프에 넣지 않는다.
            elapsed = batch.hist_feat[..., 0].masked_fill(~batch.hist_mask, float("inf"))
            ordered, order = elapsed.sort(dim=1)
            groups = torch.cat([torch.zeros_like(order[:, :1]),
                                (ordered[:, 1:] != ordered[:, :-1]).long()], dim=1).cumsum(dim=1)
            time_ids = torch.empty_like(order).scatter_(1, order, groups)
            for layer in self.encoder:
                hist = layer(hist, time_ids, batch.hist_var, batch.hist_mask, self.cfg.n_hist_vars + 1)

        # 환자마다 환자 특성 1개, 변수별 마지막 관측, 개별 과거 측정 순으로 토큰을 이어 붙여 Transformer의 입력을 만든다.
        tokens = torch.cat([static, anchor, hist], dim=1)
        # 환자 특성과 변수별 마지막 관측을 나타내는 토큰은 모두 True로 표시한다.
        # 과거 측정 부분은 hist_mask를 써서 실제 기록은 True, 환자마다 다른 기록 길이를 맞추려고 채운 빈 칸은 False로 표시한다.
        valid = torch.cat(
            [
                torch.ones(B, 1 + self.cfg.n_out_vars, dtype=torch.bool, device=device),
                batch.hist_mask,
            ],
            dim=1,
        )
        # Transformer는 ~valid가 True인 빈 칸을 참조 대상에서 빼고, 실제 토큰끼리 정보를 주고받아 각 토큰의 벡터를 갱신한다.
        memory = self.encoder(tokens, src_key_padding_mask=~valid) if self.cfg.history_encoder == "transformer" else tokens
        # 이후 예측 질의가 필요한 기록을 골라 읽을 수 있도록 정규화한 토큰 벡터와 유효 표시를 함께 넘긴다.
        return self.memory_norm(memory), valid

    def condition_queries(
        self,
        memory: torch.Tensor,
        memory_valid: torch.Tensor,
        query_time: torch.Tensor,
        query_var: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        """예측할 변수와 시각에 맞춰 환자 이력에서 관련 정보를 모아 generator에 전달할 조건 벡터 h [B, Q, d]를 만든다.

        예를 들어 3시간 뒤 심박수를 예측할 때는 '심박수'와 '+3시간'을 합쳐 어떤 정보를 찾을지 나타내는 질의 벡터를 만든다.
        Cross-attention은 이 벡터로 환자 이력(memory)을 읽고, 모델이 해당 예측과 관련성이 높다고 판단한 기록을 더 많이 반영한다.
        """
        # 변수 embedding과 시간 embedding을 더해 무엇을 언제 예측할지 표현한다.
        q = self.query_var_emb(query_var) + self.time_enc(query_time)
        if not self.cfg.query_self_attn:
            # 각 질의가 환자 이력을 독립적으로 읽어 자기 예측에 필요한 정보를 모은다.
            for layer in self.decoder:
                q = layer(q, memory, ~memory_valid)
            return self.out_norm(q)
        # Query self-attention을 켜면 질의끼리도 정보를 주고받으며 환자 이력을 읽는다.
        h = self.decoder(
            q,
            memory,
            tgt_key_padding_mask=_safe_padding_mask(query_mask),
            memory_key_padding_mask=~memory_valid,
        )
        return self.out_norm(h)
