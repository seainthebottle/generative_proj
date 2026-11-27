"""이력 인코더와 질의 조건부 표현(project_plan.md 5.1, 5.2의 1단계).

- 이력 인코더: [정적 공변량 토큰, 출력 변수별 anchor 토큰, 48시간 이력 토큰]을 Transformer
  encoder로 요약해 memory를 만든다. 2단계 분류기는 이 encode_history를 고정해서 같이 쓴다.
- 질의 decoder: 질의(시각, 출력 변수)마다 memory에 cross-attention해서 정규화 흐름의 조건 h_k를 만든다.
  질의 값 y는 보지 않는다(조건은 y와 무관해야 흐름이 가역이다).
  - query_self_attn = True(예전 체크포인트): 질의끼리도 self-attention한다. 그러면 h_k가 같은 사례의 다른 질의,
    곧 "무엇이 언제 측정되는가"를 본다. 학습 자료에서 잦은 측정은 중증의 표시라, 모든 변수를 매시간 질의하는
    격자 생성에서 연속 값이 중증 쪽으로 치우쳤다(strategy_v4 격자 채점, 12–24h: lactate +1.2~1.8 mmol/L,
    pH −0.04~−0.06, GCS 운동 −0.3~−0.7, CRPS 최대 1.9배). 실제 사용에서는 미래 측정 시각을 모른다.
  - query_self_attn = False: 질의마다 독립으로 cross-attention + feed-forward만 한다. h_k는 자기 (시각, 변수)와
    이력만 본다. 질의 사이의 결합은 흐름의 SITA가 맡는다(ProFITi의 핵심 요소는 그대로).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from .batch import ForecastBatch


@dataclass
class ProFITiConfig:
    n_hist_vars: int  # 이력 변수 수(ID 1..n, 0은 padding)
    n_out_vars: int  # 출력 변수 수(번호 0..n-1)
    n_hist_feats: int = 0  # 이력 토큰의 부가 특성 수(log1p 나이, log1p 저장 지연, 처치 상태 열)
    n_static: int = 0
    static_cat_cardinalities: tuple[int, ...] = field(default_factory=tuple)
    n_strategies: int = 0  # 0이면 전략 조건 없음 p(Y|H), 2이면 전략 조건 기준선 p(Y|H,a)
    d_model: int = 64
    n_heads: int = 4
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    dim_ff: int = 128
    dropout: float = 0.1
    n_flow_blocks: int = 3
    d_attn: int = 32  # SITA의 query/key 차원
    # SITA 비대각 제한. "row": 행 대각 우세(ρ) — 역변환이 질의 수와 무관하게 안정.
    # "sqrt": 예전 방식(행 위치의 제곱근으로 나눔). 이 키가 없는 예전 체크포인트를 읽을 때만 쓴다.
    sita_norm: str = "row"
    sita_rho: float = 0.9
    horizon_hours: float = 24.0
    # 질의 decoder의 질의 간 self-attention. 키가 없는 예전 체크포인트는 True(위 모듈 설명).
    query_self_attn: bool = True
    # 이산 상태 사슬(models/states.py). True이면 support_state·death를 흐름에서 빼고 시간별 범주 사슬로 낸다.
    # 흐름은 그 경로를 조건으로 연속 변수를 낸다. 생성값을 정규화 단위로 돌려주려고 support_state의 중심/척도를 둔다.
    discrete_states: bool = False
    ss_var: int = -1
    death_var: int = -1
    ss_center: float = 0.0
    ss_scale: float = 1.0
    n_path_layers: int = 2
    # 상태 사슬 구조. "ctx": 시각별 문맥을 cross-attention 한 층으로 한 번 만든다(strategy_v3).
    # "decoder": 층마다 이력을 다시 읽는 인과 decoder(StateDecoder). 키가 없는 예전 체크포인트는 "ctx".
    path_arch: str = "ctx"
    # True이면 상태 사슬이 전용 이력 인코더를 쓴다. 사슬(p(S|H,a))과 흐름(p(Y_연속|S,H,a))의 매개변수가
    # 겹치지 않아, 학습에서 성분별로 early stopping·epoch 선택을 따로 한다(training.fit).
    state_encoder: bool = False
    # 급변 점수 s(features/abrupt.py)를 조건으로: 사슬이 이력으로 s의 분포를 예측하고(정규분포), 상태 사슬과 연속 흐름은
    # s를 조건으로 받는다. 학습은 실제 s, 생성은 예측 분포에서 뽑은 s. discrete_states + path_arch "decoder"가 필요하다.
    abrupt_cond: bool = False
    # True이면 s를 흐름 조건 h에 시각별 FiLM(h·(1+γ(s,t)) + β(s,t))으로도 직접 넣는다(v7). abrupt_cond가 필요하다.
    # v6는 s를 h에 더한 뒤 경로 cross-attention·LayerNorm을 거쳐 흐름에 닿아, 실제 s를 줘도 생성 급변 점수의
    # 기울기가 0.58에 그쳤다.
    abrupt_film: bool = False
    # 급변 점수 예측기에 직접 넣는 t₀ 이전 구간 통계 차원(CaseAssembler.abrupt_pre, strategy_v8). 0이면 넣지 않는다.
    abrupt_pre_dim: int = 0
    # 처치 사슬(models/states.py TreatDecoder, strategy_v9): 시간별 진정제·승압제 on/off를 상태 경로 뒤에 생성하고,
    # 연속 흐름은 질의 시각의 처치를 조건으로 받는다. discrete_states + path_arch "decoder"가 필요하다.
    treat_chain: bool = False
    # 연속 생성기: "nf"(ProFITi 정규화 흐름) | "fm"(조건부 Flow Matching, models/fm.py). 키가 없는 예전 체크포인트는 "nf".
    generator: str = "nf"
    fm_layers: int = 3  # velocity 네트워크의 질의 self-attention 층 수
    fm_steps: int = 16  # 생성 때 중점법 적분 단계 수(평가에서 바꿀 수 있다)
    # classifier-free guidance: 학습 때 흐름 쪽 전략 조건을 이 확률로 "모름"(학습되는 null 임베딩)으로 바꾼다.
    cfg_drop: float = 0.0
    # 발관 예측 보강 및 분포형 급변 분류기 결합(exp-extubation-sofa-abrupt):
    # - query_anchor_cond: 질의 조건 h_k에 해당 출력 변수의 직전 anchor [값, 경과시간, 유무]와 전략 임베딩을 직접 주입
    # - strategy_heads: StateDecoder·TreatDecoder에 전략 임베딩을 매 시각 직접 넣고 발관/유지 전용 출력 head 분리
    # - clf_cond_dim: 발관 전 분류기 요약 특성(clf_feat) 차원(0이면 안 씀)
    # - abrupt_clf_bins: 분포형 급변 분류기의 구간 수(0이면 내부 정규분포 head 사용, >0이면 계층화 역CDF 표집)
    # - abrupt_var_film: 변수별·anchor 상대 급변 FiLM 변조
    query_anchor_cond: bool = False
    strategy_heads: bool = False
    clf_cond_dim: int = 0
    abrupt_clf_bins: int = 0
    abrupt_var_film: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["static_cat_cardinalities"] = list(self.static_cat_cardinalities)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ProFITiConfig":
        d = dict(d)
        d["static_cat_cardinalities"] = tuple(d.get("static_cat_cardinalities", ()))
        d.setdefault("sita_norm", "sqrt")  # sita_norm 도입 전에 저장된 체크포인트
        return cls(**d)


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

    def __init__(self, cfg: ProFITiConfig):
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
        if getattr(cfg, "query_anchor_cond", False):
            self.query_anchor_proj = nn.Linear(3, d)
            self.query_strat_emb = nn.Embedding(3, d) if cfg.n_strategies > 0 else None  # 0 발관, 1 유지, 2 미지정
        else:
            self.query_anchor_proj = self.query_strat_emb = None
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
        anchor: torch.Tensor | None = None,
        strategy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """질의별 조건 h [B, Q, d]."""
        q = self.query_var_emb(query_var) + self.time_enc(query_time)
        if self.query_anchor_proj is not None and anchor is not None:
            idx = query_var.clamp(0, self.cfg.n_out_vars - 1).unsqueeze(-1).expand(-1, -1, 3)
            q = q + self.query_anchor_proj(anchor.gather(1, idx))
            if self.query_strat_emb is not None and strategy is not None:
                st_idx = torch.where(strategy < 0, torch.full_like(strategy, 2), strategy.clamp(0, 1))
                q = q + self.query_strat_emb(st_idx).unsqueeze(1)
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
