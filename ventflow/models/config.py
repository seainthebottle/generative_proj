"""예측 모델 설정(ModelConfig). 체크포인트의 "config"는 이 dataclass의 to_dict()다."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ModelConfig:
    """예측 모델(ForecastModel) 설정. 골격(인코더·사슬)과 연속값 generator(NF: n_flow_blocks·sita_*, FM: fm_*)의 항목이
    한 평평한 dict로 체크포인트에 저장된다. generator는 generator로 고른다."""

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
    history_encoder: str = "transformer"
    # 이력 토큰에 측정 경과 시간(t₀ − 측정 시각)의 Fourier encoding을 더한다(encoder.py TimeEncoding, 주기 24h/n).
    # 기본 이력 토큰은 log1p(경과 h) 하나를 선형으로만 넣는다. 키가 없는 예전 체크포인트는 False.
    hist_time_enc: bool = False
    grafiti_query_channels: tuple[int, ...] = ()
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
    # 처치 채널 사슬(models/states.py TherapyDecoder, data/therapy.py): 채널별 범주 수. 비어 있으면 진정제·승압제
    # on/off 결합 범주(TreatDecoder). treat_chain이 필요하다. 생성에서 채널마다 실제 처치로 고정할 수 있다.
    therapy_sizes: tuple = ()
    # 처치 채널 묶음(채널 번호 튜플들, data/therapy.py GROUPS 순서). treat_drop의 묶음 가리기에 쓴다.
    therapy_groups: tuple = ()
    # 처치 조건 가리기(re_v22): 학습 때 사례마다 이 확률로 연속 generator에 주는 처치를 모두 "모름"으로, 또 이 확률로
    # 한 묶음만 "모름"으로 바꾼다(처치 사슬 손실은 그대로). 생성에서 처치 guidance(ForecastModel.treat_w)의 비교 조건이 된다.
    treat_drop: float = 0.0
    # 처치를 generator에 직접(re_v22, models/states.py TherapyWindow): 질의 시각 k의 k·k−1·k−2시 처치와 t₀ 대비 변화로
    # 처치 표현을 만들어 FM mix velocity의 층마다 FiLM으로 조절한다(0으로 시작). therapy_sizes와 fm_arch "mix"가 필요하다.
    therapy_film: bool = False
    # 연속값 generator: "nf"(ProFITi 정규화 흐름) | "fm"(조건부 Flow Matching, models/fm.py). 키가 없는 예전 체크포인트는 "nf".
    generator: str = "nf"
    fm_layers: int = 3  # velocity 네트워크의 층 수(attn: 질의 self-attention 층, mix: pointwise 잔차 블록)
    # velocity 네트워크 구조(models/fm.py). "attn": 질의 self-attention(측정 패턴을 볼 수 있음) |
    # "mix": pointwise 중심 + 잔차 선형 mixing(측정 패턴이 중심을 옮기지 못하게). 키가 없는 예전 체크포인트는 "attn".
    fm_arch: str = "attn"
    # FM base noise의 중심(models/fm.py FMGenerator.prior_mean). "none": N(0, I) | "locf": 질의 변수의 마지막 관측값
    # (anchor, 관측이 없으면 0)을 중심으로 한 N(μ, I). FM은 y − μ를 학습하고 생성 뒤 μ를 더한다. 키가 없으면 "none".
    fm_prior: str = "none"
    # FM base noise의 공분산(models/fm.py). "iid": 단위 행렬 | "gp": 같은 변수의 서로 다른 질의끼리
    # (1 − η_v)·[ρ_v + (1 − ρ_v)·exp(−|Δt|/ℓ_v)]. fm_noise_*는 변수 번호 순(길이 n_out_vars, fit_fm_noise.py가 추정).
    # fm_noise_nugget이 비어 있으면 η = 0(nugget 도입 전 설정).
    fm_noise: str = "iid"
    fm_noise_rho: tuple = ()
    fm_noise_ell: tuple = ()
    fm_noise_nugget: tuple = ()
    # 변수 사이 상관(models/fm.py gp_covariance, linear model of coregionalization): 같은 시각의 변수 간 상관 행렬 R을
    # 변수 번호 순 V×V로 편 것. 비어 있으면 변수 간 상관 없음.
    fm_noise_cross: tuple = ()
    fm_steps: int = 16  # 생성 때 중점법 적분 단계 수(평가에서 바꿀 수 있다)
    # classifier-free guidance: 학습 때 흐름 쪽 전략 조건을 이 확률로 "모름"(학습되는 null 임베딩)으로 바꾼다.
    cfg_drop: float = 0.0
    # 연속값 generator가 t₀ 이후 상태·처치 경로를 조건으로 받지 않는다(학습과 생성 모두 "모름"). 결정은 첫 상태로 정해지므로
    # 경로를 받으면 결정 없이 학습한 모델도 결정을 아는 셈이 된다. 실험 2 classifier guidance에서 결정이 분류기로만 들어가게 한다.
    flow_path_free: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["static_cat_cardinalities"] = list(self.static_cat_cardinalities)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        d["static_cat_cardinalities"] = tuple(d.get("static_cat_cardinalities", ()))
        d.setdefault("sita_norm", "sqrt")  # sita_norm 도입 전에 저장된 체크포인트
        for k in ("fm_mix_norm", "fm_mix_window", "fm_mix_cross", "fm_noise_cross_scale", "fm_noise_cross_ell"):  # 지운 local mixing(strategy_v12–v15는 기본값 "all")
            d.pop(k, None)
        for k in ("fm_noise_rho", "fm_noise_ell", "fm_noise_nugget", "fm_noise_cross", "therapy_sizes"):
            d[k] = tuple(d.get(k, ()))
        d["therapy_groups"] = tuple(tuple(g) for g in d.get("therapy_groups", ()))
        d["grafiti_query_channels"] = tuple(d.get("grafiti_query_channels", ()))
        return cls(**d)
