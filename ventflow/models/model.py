"""예측 모델의 공통 컨테이너: ForecastModel과 build_model.

ForecastModel = 이력 인코더(encoder.py) + (상태·처치 사슬, states.py) + 연속값 generator(generator.py의 ContinuousGenerator).
연속값 generator는 cfg.generator로 고른다: "nf"는 ProFITi Normalizing Flow(nf.py), "fm"은 조건부 Flow Matching(fm.py).
인코더·사슬·classifier-free guidance·생성 순서는 generator와 무관하게 이 파일 하나에 있으므로, NF와 FM의 비교는
연속값 generator만 다른 비교다.

discrete_states(models/states.py): support_state·death 질의를 연속값 generator에서 빼고 시간별 6상태 사슬로 낸다.
    log p(Y | H, a) = log p(S | H, a) + log p(Y_연속 | S, H, a)
연속값 generator의 조건 h에는 경로가 들어간다(학습은 관측 경로, 생성은 사슬에서 뽑은 경로). 생성할 때 support_state·death
질의 자리에는 뽑은 경로의 ⌈t⌉시 값(정규화 단위)을 넣으므로, 출력 형식은 연속값 generator만 쓰는 모델과 같다.

체크포인트: 연속값 generator의 속성 이름은 generator와 무관하게 flow라 매개변수 키가 flow.*이다. 체크포인트 표기는
"architecture": "forecast_model"이고, 예전 표기 "profiti"도 읽는다(training.py).
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import nn

from .batch import ForecastBatch
from .config import ModelConfig
from .encoder import ConditionEncoder
from .grafiti import GraFITiEncoder
from .generator import ContinuousGenerator, build_generator
from .states import (DEAD, N_HOURS, N_TX, TX_UNKNOWN, PathConditioner, StateDecoder, StatePathModel, TherapyCondition,
                     TherapyDecoder, TherapyWindow, TreatDecoder, carry_alive, hour_index)

_LOG_2PI = math.log(2 * math.pi)

# ============================================================================================================
# 전체 모델: 이력 인코더 + (상태·treatment 사슬) + 연속값 generator(NF 또는 FM)
# ============================================================================================================

class ForecastModel(nn.Module):
    """p(Y | H) (n_strategies = 0) 또는 전략 조건 기준선 p(Y | H, a) (n_strategies = 2).

    generator를 주지 않으면 cfg.generator에 맞는 연속값 generator를 만든다(build_generator).
    """

    def __init__(self, cfg: ModelConfig, generator: ContinuousGenerator | None = None):
        super().__init__()
        self.cfg = cfg
        encoder_type = GraFITiEncoder if cfg.history_encoder == "grafiti-original" else ConditionEncoder
        self.encoder = encoder_type(cfg)
        # 연속값 generator(generator.py의 인터페이스 loss·decode·guidance_log_ratio만 부른다). generator 전용 설정
        # (NF의 n_flow_blocks·sita_*, FM의 fm_*)의 검증과 상태는 generator 안에 있다.
        # 속성 이름은 generator와 무관하게 flow로 두어 성분 구분·체크포인트 키 규칙을 같게 한다
        self.flow = generator if generator is not None else build_generator(cfg)
        if getattr(cfg, "cfg_drop", 0.0) > 0:
            if cfg.n_strategies == 0:
                raise ValueError("cfg_drop(classifier-free guidance)은 전략 조건 모델에서만 쓴다.")
            if not (cfg.discrete_states and cfg.state_encoder):
                raise ValueError("cfg_drop에는 전용 상태 인코더(discrete_states, state_encoder)가 필요하다.")
        # classifier-free guidance 세기(생성 때). FM은 속도 결합, NF는 밀도 비를 내고 재표집은
        # guidance/sampler.py의 CFGSampler가 한다
        self.cfg_w = 1.0
        self.last_log_ratio: torch.Tensor | None = None  # NF: 마지막 생성의 log p(Y_연속|H,c) − log p(Y_연속|H,∅) [n, B]
        if cfg.discrete_states:
            if cfg.ss_var < 0 or cfg.death_var < 0:
                raise ValueError("discrete_states에는 ss_var·death_var(출력 변수 번호)가 필요합니다.")
            if cfg.path_arch not in ("ctx", "decoder"):
                raise ValueError(f"path_arch: {cfg.path_arch}")
            self.states = StateDecoder(cfg) if cfg.path_arch == "decoder" else StatePathModel(cfg)
            self.path_cond = PathConditioner(cfg)
            path_cfg = replace(cfg, history_encoder="transformer") if cfg.history_encoder == "grafiti" else cfg
            self.state_encoder = encoder_type(path_cfg) if cfg.state_encoder else None
            if cfg.abrupt_cond and cfg.path_arch != "decoder":
                raise ValueError("abrupt_cond에는 path_arch='decoder'가 필요합니다.")
            if getattr(cfg, "abrupt_film", False) and not cfg.abrupt_cond:
                raise ValueError("abrupt_film에는 abrupt_cond가 필요합니다.")
            if getattr(cfg, "treat_chain", False):
                if cfg.path_arch != "decoder":
                    raise ValueError("treat_chain에는 path_arch='decoder'가 필요합니다.")
                if getattr(cfg, "therapy_sizes", ()):  # 처치 채널 사슬(FiO₂·환기 설정·수액·약물)
                    self.treats = TherapyDecoder(cfg)
                    self.treat_cond = TherapyCondition(cfg.therapy_sizes, cfg.d_model)
                    if getattr(cfg, "therapy_film", False):  # 처치를 generator에 직접(re_v22)
                        if getattr(cfg, "generator", "nf") != "fm" or getattr(cfg, "fm_arch", "attn") != "mix":
                            raise ValueError("therapy_film에는 generator='fm', fm_arch='mix'가 필요합니다.")
                        self.treat_film = TherapyWindow(cfg.therapy_sizes, cfg.d_model)
                else:
                    self.treats = TreatDecoder(cfg)
                    self.treat_cond = nn.Embedding(N_TX + 1, cfg.d_model)  # 질의 시각의 처치 → generator 조건(flow 성분)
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
        self.fixed_treat: torch.Tensor | None = None  # [B, 24(, K)] 주면 처치를 지정해 생성(−1 자유)
        # 처치 채널 사슬: 생성에서 실제 처치(batch.treat_path)로 고정할 채널 번호. 실제값과 대조할 때 쓴다
        # (실제 처치는 t₀ 이후 정보이므로 예측 성능이 아니라 '처치가 실제와 같을 때의 생리 경과'를 본다).
        self.fix_actual: tuple[int, ...] = ()
        # 공통 경로 비교: (상태 경로 [n·B, 24], 처치 경로 [n·B, 24(, K)] 또는 None)을 주면 사슬에서 뽑지 않고 이 경로로
        # 연속값만 생성한다. 다른 모델이 뽑은 경로를 그대로 받아 연속값 generator만 비교할 때 쓴다.
        self.fixed_paths: tuple[torch.Tensor, torch.Tensor | None] | None = None
        # 처치 guidance 세기(FM, treat_drop으로 학습한 모델): 처치를 아는 조건과 처치만 '모름'인 조건의 속도 차이를 w_t배로.
        self.treat_w = 1.0

    # ----- 성분(상태 사슬 / flow) -----
    @property
    def separate_components(self) -> bool:
        """사슬과 flow가 매개변수를 공유하지 않는가(전용 인코더). 그러면 성분별로 epoch를 고를 수 있다."""
        return bool(self.cfg.discrete_states and self.cfg.state_encoder)

    @staticmethod
    def component_of(param_name: str) -> str:
        return "path" if param_name.startswith(("states.", "state_encoder.", "treats.")) else "flow"

    def _film(self, h: torch.Tensor, time: torch.Tensor, tpath: torch.Tensor, treat0: torch.Tensor) -> torch.Tensor:
        """therapy_film이면 generator 조건 뒤에 처치 표현을 이어 붙인다 [.., 2d](models/fm.py MixVelocityField)."""
        if getattr(self, "treat_film", None) is None:
            return h
        return torch.cat([h, self.treat_film(time, tpath, treat0).to(h.dtype)], dim=-1)

    def _drop_treat(self, tp: torch.Tensor, t0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """학습 때 generator에 주는 처치 가리기(treat_drop): 사례마다 확률 p로 전부, 또 확률 p로 한 묶음만 −1."""
        p = float(getattr(self.cfg, "treat_drop", 0.0))
        if not (self.training and p > 0 and tp.dim() == 3):
            return tp, t0
        B, K = tp.shape[0], tp.shape[-1]
        u = torch.rand(B, device=tp.device)
        hide = torch.zeros(B, K, dtype=torch.bool, device=tp.device)
        hide |= (u < p)[:, None]  # 전부
        groups = getattr(self.cfg, "therapy_groups", ()) or tuple((k,) for k in range(K))
        one = (u >= p) & (u < 2 * p)  # 한 묶음
        g = torch.randint(len(groups), (B,), device=tp.device)
        for gi, idx in enumerate(groups):
            m = one & (g == gi)
            hide[:, list(idx)] |= m[:, None]
        tp = torch.where(hide[:, None, :], torch.full_like(tp, -1), tp)
        t0 = torch.where(hide, torch.full_like(t0, -1), t0)
        return tp, t0

    def _with_treat(self, h: torch.Tensor, time: torch.Tensor, tpath: torch.Tensor) -> torch.Tensor:
        """generator 조건 h에 질의 시각(⌈t⌉시)의 처치 임베딩을 더한다. tpath [N, 24](−1 모름)."""
        if isinstance(self.treat_cond, TherapyCondition):
            return self.treat_cond(h, time, tpath)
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
        if isinstance(self.encoder, GraFITiEncoder):
            h, memory, memory_valid = self.encoder.encode_condition(batch, time, var, mask)
            if self.cfg.discrete_states and self.state_encoder is None:
                memory, memory_valid = self.encoder.encode_history(batch)
        else:
            memory, memory_valid = self.encoder.encode_history(batch)
            h = self.encoder.condition_queries(memory, memory_valid, time, var, mask)
        return {"perm": perm, "time": time, "var": var, "mask": mask, "h": h,
                "memory": memory, "memory_valid": memory_valid}

    def _state_query(self, var: torch.Tensor) -> torch.Tensor:
        return (var == self.cfg.ss_var) | (var == self.cfg.death_var)

    def flow_mask(self, var: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Flow가 맡는 질의. 이산 상태 사슬이 있으면 support_state·death는 뺀다."""
        return mask & ~self._state_query(var) if self.cfg.discrete_states else mask

    def log_prob_parts(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
        """[상목] 학습 손실을 계산하고 검증에서 어디가 잘 맞는지 확인할 수 있도록, 모델이 실제 경과를 얼마나 잘 설명하는지 연속값·상태 경로·처치 경로·급변 점수별로 평가한다.

        모든 반환 텐서의 모양은 [B]이며, 각 점수의 항 수는 같은 이름에 `_n`을 붙인 키에 저장한다.
        - `flow`는 generator가 담당하는 질의의 점수다.
          NF는 log-likelihood, FM은 CFM loss에 −½을 곱한 값을 반환한다.
        - `path`, `treat`, `abrupt`는 각각 상태 경로, 처치 경로, 급변 점수의 log-likelihood다.
          각 성분은 해당 모델 옵션을 사용할 때 반환한다.
        """
        # 생성 시 classifier-free guidance에 필요한 두 예측을 만들 수 있도록, 연속값 generator를 전략과 상태·처치 경로를 아는 경우와 모르는 경우 모두에서 학습한다.
        # 예를 들어 cfg_drop이 0.1이면 학습 사례마다 10% 확률로 이 정보를 generator에 전달할 때 가린다.
        # 선택된 사례의 전략 ID를 -1(모름)로 바꾼 배치를 연속값 generator의 인코더에 넘긴다.
        fb, drop = batch, None
        if self.training and getattr(self.cfg, "cfg_drop", 0.0) > 0: # [상목] CFG drop이 0보다 크게 지정된 경우만 작동
            drop = torch.rand(batch.batch_size, device=batch.strategy.device) < self.cfg.cfg_drop
            fb = replace(batch, strategy=torch.where(drop, torch.full_like(batch.strategy, -1), batch.strategy))
        # 같은 사례에서 generator에 전달할 상태·처치 경로의 24개 시각을 모두 -1로 가린다.
        unk = lambda x: x if drop is None else torch.where(  # noqa: E731
            drop.reshape(-1, *([1] * (x.dim() - 1))), torch.full_like(x, -1), x)
        # flow_path_free면 t₀ 이후 상태·처치 경로를 generator 조건에 항상 '모름'으로 준다(사슬 학습에는 그대로 쓴다).
        future = (lambda x: torch.full_like(x, -1)) if self.cfg.flow_path_free else unk  # noqa: E731

        # Generator가 실제 관측값을 평가할 수 있도록 각 질의의 조건과 관측값을 같은 순서로 맞춘다.
        # Generator가 맡은 관측값만 점수에 반영하도록 패딩과 상태 사슬이 담당하는 질의는 제외한다.
        c = self.condition(fb)
        y = torch.gather(batch.query_value, 1, c["perm"])
        fmask = self.flow_mask(c["var"], c["mask"])
        h = c["h"]
        out = {}
        if self.cfg.discrete_states:
            path = batch.state_path
            if path.shape != (batch.batch_size, N_HOURS):
                raise ValueError("이산 상태 사슬 모델에는 batch.state_path [B, 24]가 필요합니다.")
            # 전용 상태 인코더는 원본 배치에서 관측 이력과 전략을 읽는다.
            # 전용 인코더가 없으면 연속값 generator의 인코더가 계산한 이력 표현을 공유한다.
            mem, valid = self._state_memory(batch, c)
            s = None
            if self.cfg.abrupt_cond:
                s = batch.abrupt
                if s.shape != (batch.batch_size,):
                    raise ValueError("급변 조건 모델에는 batch.abrupt [B]가 필요합니다.")
                # 이전 구간의 통계와 이력으로 정규분포의 평균과 표준편차를 구한다.
                # 관측 급변 점수의 log-likelihood를 계산하고, 유한한 점수만 합산에 포함한다.
                mu, sd = self.states.abrupt_dist(mem, batch.abrupt_pre)
                known = torch.isfinite(s)
                ll = -0.5 * ((torch.nan_to_num(s) - mu) / sd) ** 2 - torch.log(sd) - 0.5 * _LOG_2PI
                out["abrupt"], out["abrupt_n"] = torch.where(known, ll, torch.zeros_like(ll)), known.long()
            # 관측 상태 경로를 평가한다. 급변 조건을 쓰면 관측 급변 점수 s도 전달한다.
            out["path"], out["path_n"] = self._path_log_prob(mem, valid, path, s)
            if self.treats is not None:
                tp = batch.treat_path
                want = (batch.batch_size, N_HOURS) + ((len(self.treats.sizes),) if isinstance(self.treats, TherapyDecoder) else ())
                if tuple(tp.shape) != want:
                    raise ValueError(f"처치 사슬 모델에는 batch.treat_path {list(want)}가 필요합니다.")
                # 마지막 관측 처치(treat0)와 관측 상태 경로를 바탕으로 처치 경로를 평가한다.
                out["treat"], out["treat_n"] = self.treats.log_prob(mem, valid, tp, batch.treat0, path)
                # 질의 시각에 해당하는 처치 정보를 generator 조건 h에 더한다(treat_drop이면 일부 사례는 가린다).
                tpc, t0c = self._drop_treat(future(tp), unk(batch.treat0))
                h = self._with_treat(h, c["time"], tpc)
            # 같은 방식으로 상태 정보를 더한다. 급변 점수 s는 cfg_drop 적용 시에도 전달한다.
            h = self.path_cond(h, c["time"], future(path), s)
            if self.treats is not None:
                h = self._film(h, c["time"], tpc, t0c)

        # FM 평가에는 고정 시드를 써서 같은 배치에서 보간 시각과 시작 잡음을 재현한다.
        gen = None if self.training else torch.Generator().manual_seed(0)
        out["flow"] = self.flow.loss(y, h, fmask, time=c["time"], var=c["var"], anchor=batch.anchor, generator=gen)
        # 사례별로 generator 점수에 포함된 질의 수를 센다.
        out["flow_n"] = fmask.sum(-1)
        return out

    @property
    def is_fm(self) -> bool:
        return getattr(self.cfg, "generator", "nf") == "fm"

    def flow_inputs(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
        """연속값 generator의 입력(정렬 순서): y, h, fmask, time, var [B, Q(, d)]. 
        h는 log_prob_parts와 같은 조건(관측된 상태·처치 경로, cfg_drop 없음)이다. 
        Generator별 진단(예: FM 잔차, fit_fm_noise.py)에 쓴다."""
        c = self.condition(batch)
        h = c["h"]
        if self.cfg.discrete_states:
            s = batch.abrupt if self.cfg.abrupt_cond else None
            path, tpath = batch.state_path, batch.treat_path
            if self.cfg.flow_path_free:
                path = torch.full_like(path, -1)
                tpath = None if tpath is None else torch.full_like(tpath, -1)
            if self.treats is not None:
                h = self._with_treat(h, c["time"], tpath)
            h = self.path_cond(h, c["time"], path, s)
            if self.treats is not None:
                h = self._film(h, c["time"], tpath, batch.treat0)
        return {"y": torch.gather(batch.query_value, 1, c["perm"]), "h": h,
                "fmask": self.flow_mask(c["var"], c["mask"]), "time": c["time"], "var": c["var"]}

    def log_prob(self, batch: ForecastBatch, abrupt_weight: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """log p(Y | H, a)와 포함된 질의 수를 리턴한다. [B], [B]
        abrupt_weight: 학습 목적에서 급변 점수 항의 가중(항 수도 같은 배수로 센다). 1이면 로그우도 그대로.
        급변 점수는 사례당 1항이라 사슬 24항·연속 질의 100여 항 사이에서 거의 학습되지 않는다(strategy_v8)."""
        p = self.log_prob_parts(batch) # [상목] 각 성분별 점수와 항 수를 계산한다.
        logp, n = p["flow"], p["flow_n"].to(p["flow"].dtype)
        for k, wk in (("path", 1.0), ("treat", 1.0), ("abrupt", abrupt_weight)):
            if k in p:
                logp, n = logp + wk * p[k], n + wk * p[f"{k}_n"].to(logp.dtype)
        return logp, n

    def nll(self, batch: ForecastBatch) -> torch.Tensor:
        """실제 질의 하나당 평균 음의 로그우도."""
        logp, n = self.log_prob(batch)
        return -logp.sum() / n.sum().clamp(min=1)

    # ----- 샘플링(생성) -----
    @torch.no_grad()
    def sample(
        self,
        batch: ForecastBatch,
        n_samples: int,
        generator: torch.Generator | None = None,
        first_allowed: torch.Tensor | None = None,
        physiology_guidance=None,
    ) -> torch.Tensor:
        """ 미래값을 샘플링한다.
        리턴: [n_samples, B, Q] 정규화 값. 입력 질의 순서를 따르며 padding 질의는 NaN.
        - batch: ForecastBatch,
        - n_samples: 샘플 수,
        - generator: 샘플링에 쓸 난수 생성기. None이면 torch.randn의 기본 생성기를 쓴다. 잡음은 CPU에서 만들어 장치로 옮기므로, 같은 seed면 장치가 달라도 같은 잡음을 쓴다.
        - first_allowed [B, 6]: 발관·유지 시나리오에 맞는 초기 경과를 뽑기 위해, 사례마다 1시간 뒤에 허용할 상태를 True로 표시한다.
          첫 시각의 생존 상태는 발관 시나리오에서 침습 환기를 받지 않는 상태로, 유지 시나리오에서 침습 환기를 받는 상태로 제한한다.
          2시간 뒤부터는 (도로 바뀔 수도 있어서) 선정된 상태를 바탕으로 경로를 이어 생성한다.
        """
        # 첫 상태를 제한하려면 시간별 범주 확률을 계산하는 이산 상태 사슬이 필요하다.
        if first_allowed is not None and not self.cfg.discrete_states:
            raise ValueError("첫 상태 제약에는 이산 상태 사슬(discrete_states)이 필요합니다.")
        if physiology_guidance is not None and not (self.is_fm and self.cfg.discrete_states):
            raise ValueError("생성 중 생리 guidance에는 FM과 이산 상태 사슬이 필요합니다.")
        c = self.condition(batch)
        B, Q, d = c["h"].shape
        h = c["h"].unsqueeze(0).expand(n_samples, B, Q, d).reshape(n_samples * B, Q, d)
        mask = c["mask"].unsqueeze(0).expand(n_samples, B, Q).reshape(n_samples * B, Q)
        z = torch.randn(n_samples * B, Q, generator=generator).to(h.device, h.dtype)
        h_null = None
        self.last_log_ratio = None
        # classifier-free guidance를 쓰면 조건을 모두 가린 h_null을 만든다. 학습 때는 이미 무작위로 뺐으므로 생성 때만 한다.
        if self.cfg_w != 1.0 and self.encoder.strategy_null is not None:
            c0 = self.condition(replace(batch, strategy=torch.full_like(batch.strategy, -1)))
            h_null = c0["h"].unsqueeze(0).expand(n_samples, B, Q, d).reshape(n_samples * B, Q, d)
        # 급변 점수는 예측 분포에서 뽑거나(batch.abrupt) 실제 점수를 쓴다. 실제 점수를 쓰면 생성이 그만큼 급격해지는지 보는 점검용이다(실제 미래 정보를 쓰므로 예측 성능 평가에는 쓰지 않는다).
        if self.cfg.discrete_states:
            y_sorted = self._sample_with_states(batch, c, z, h, mask, n_samples, generator,
                                                first_allowed, h_null, physiology_guidance).reshape(n_samples, B, Q)
        else:
            y_sorted = self.flow.decode(z, h, mask, time=self._expand(c["time"], n_samples),
                                        var=self._expand(c["var"], n_samples),
                                        anchor=self._expand(batch.anchor, n_samples), h_null=h_null,
                                        w=self.cfg_w).reshape(n_samples, B, Q)

        # 정렬된 질의 순서로 되돌린다. padding 질의는 NaN으로 채운다.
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
        tail = (len(self.treats.sizes),) if isinstance(self.treats, TherapyDecoder) else ()
        u = torch.rand(n_samples * B, N_HOURS, *tail, generator=generator).to(mem.device, mem.dtype)
        sp = path.reshape(n_samples, B, N_HOURS).transpose(0, 1)
        t = self.treats.sample(mem, valid, u.reshape(n_samples, B, N_HOURS, *tail).transpose(0, 1), batch.treat0, sp,
                               self.treat_fixed(batch))
        return t.transpose(0, 1).reshape(n_samples * B, N_HOURS, *tail)

    def treat_fixed(self, batch: ForecastBatch) -> torch.Tensor | None:
        """생성에서 고정할 처치 [B, 24(, K)](−1은 모델이 뽑음). fixed_treat(지정 시나리오)가 먼저이고, 그 밖의 칸은
        fix_actual 채널만 실제 처치(batch.treat_path)로 채운다."""
        fx = self.fixed_treat
        if self.fix_actual and isinstance(self.treats, TherapyDecoder):
            keep = torch.zeros(len(self.treats.sizes), dtype=torch.bool, device=batch.treat_path.device)
            keep[list(self.fix_actual)] = True
            act = torch.where(keep, batch.treat_path, torch.full_like(batch.treat_path, -1))
            fx = act if fx is None else torch.where(fx >= 0, fx.to(act.device), act)
        return fx

    @torch.no_grad()
    def first_state_probs(self, batch: ForecastBatch) -> torch.Tensor:
        """첫 시각(+1h) 상태 분포 [B, 6](0..4 support_state, 5 사망). decoder 상태 사슬 전용."""
        if not isinstance(self.states, StateDecoder):
            raise ValueError("path_arch='decoder' 상태 사슬이 필요합니다.")
        c = self.condition(batch) if self.state_encoder is None else None
        mem, valid = self._state_memory(batch, c)
        return self.states.first_probs(mem, valid)

    def _sample_with_states(self, batch, c, z, h, mask, n, generator, first_allowed=None, h_null=None, physiology_guidance=None) -> torch.Tensor:
        """한 환자의 상태·처치 경로와 연속 임상 변수가 서로 맞물린 미래 표본을 만든다.

        상태 경로를 먼저 뽑고, 처치 모델이 있으면 그 상태 경로를 보고 처치 경로를 뽑는다.
        Generator가 두 경로를 조건으로 연속값을 뽑으면, 상태와 사망 값까지 합쳐 정렬된 질의 순서로 반환한다 [n·B, Q].
        """
        # 급변 조건을 켠 모델은 급변 점수를 먼저 정해 이후 상태와 연속값 생성에 같은 점수를 쓴다.
        s = self.draw_abrupt(batch, n, generator, cond=c) if self.cfg.abrupt_cond else None
        # 예측 1시간 뒤부터 상태를 이어 뽑는다. 발관·유지에 맞는 첫 상태를 지정했다면 첫 시간에 적용한다.
        if self.fixed_paths is not None:  # 다른 모델이 뽑은 상태·처치 경로를 그대로 쓴다
            path, fixed_tpath = self.fixed_paths
        else:
            path, fixed_tpath = self.sample_paths(batch, n, generator, cond=c, s=s, first_allowed=first_allowed), None

        # 환자마다 n개 표본을 뽑으므로 각 표본에 같은 질의 시각과 변수 목록을 붙인다.
        time, var = self._expand(c["time"], n), self._expand(c["var"], n)
        # 호흡 보조 상태와 사망은 상태 경로에서 채우므로 generator에는 연속값 질의만 맡긴다.
        fmask = self.flow_mask(var, mask)
        B = batch.batch_size
        # 생성한 상태 경로를 나중에 표본별·환자별로 확인할 수 있도록 저장한다.
        self.last_path = path.reshape(n, B, N_HOURS)
        # flow_path_free면 generator 조건에는 경로를 '모름'으로 준다. 상태·사망 출력은 그대로 뽑은 경로에서 채운다.
        cpath = torch.full_like(path, -1) if self.cfg.flow_path_free else path
        h_tnull = None
        if self.treats is not None:
            # 이미 뽑은 상태에 맞춰 처치를 생성하고, 각 연속값 질의에는 해당 시각의 처치를 알려준다.
            tpath = fixed_tpath if fixed_tpath is not None else self.sample_treats(batch, path, n, generator, cond=c)
            self.last_treat = tpath.reshape(n, B, *tpath.shape[1:])
            t0n = self._expand(batch.treat0, n)
            ctpath = torch.full_like(tpath, -1) if self.cfg.flow_path_free else tpath
            if self.treat_w != 1.0:  # 처치 guidance의 비교 조건: 처치만 '모름'
                if not self.is_fm:
                    raise ValueError("처치 guidance(treat_w)는 FM generator에서만 쓴다.")
                h_tnull = self._film(self.path_cond(self._with_treat(h, time, torch.full_like(tpath, -1)), time, cpath, s),
                                     time, torch.full_like(tpath, -1), torch.full_like(t0n, -1))
            h = self._with_treat(h, time, ctpath)
            if h_null is not None:
                # CFG의 비교용 조건에는 학습 때처럼 처치를 모른다는 표시를 넣는다.
                h_null = self._with_treat(h_null, time, torch.full_like(tpath, -1))

        # CFG의 비교용 조건은 전략과 처치에 이어 상태 경로도 가린다. 급변 점수를 쓰면 양쪽에 같은 점수를 전달한다.
        if h_null is not None:
            h_null = self.path_cond(h_null, time, torch.full_like(path, -1), s)
        # 실제로 뽑은 상태 경로를 조건에 반영한 뒤, 표본마다 시작 잡음 z에서 연속값을 생성한다.
        hc = self.path_cond(h, time, cpath, s)
        if self.treats is not None:
            hc = self._film(hc, time, ctpath, t0n)
            if h_null is not None:
                h_null = self._film(h_null, time, torch.full_like(tpath, -1), torch.full_like(t0n, -1))
        kw = {"h_tnull": h_tnull, "w_t": self.treat_w} if h_tnull is not None else {}
        if physiology_guidance is not None:
            kw["guidance"] = physiology_guidance
        y = self.flow.decode(z, hc, fmask, time=time, var=var, anchor=self._expand(batch.anchor, n),
                             h_null=h_null, w=self.cfg_w, **kw)
        # NF의 CFG는 이후 재표집에 쓸 log density ratio를 저장한다. FM은 decode에서 두 velocity를 결합한다.
        if h_null is not None:
            r = self.flow.guidance_log_ratio(y, hc, h_null, fmask)
            self.last_log_ratio = None if r is None else r.reshape(n, B)

        # 각 질의 시각에 해당하는 시간별 상태를 찾아 사망 여부와 호흡 보조 상태를 따로 꺼낸다.
        idx = hour_index(time)
        dead = (path.gather(1, idx) == DEAD).to(y.dtype)
        # 호흡 보조 출력에는 사망 범주 대신 마지막 생존 상태를 사용하고, 사망은 별도 질의에 기록한다.
        ss = carry_alive(path).gather(1, idx).to(y.dtype)
        # 연속값과 같은 결과에 담을 수 있도록 호흡 보조 상태를 정규화하고, 상태·사망 질의 자리에 각 값을 넣는다.
        y = torch.where(var == self.cfg.ss_var, (ss - self.cfg.ss_center) / self.cfg.ss_scale, y)
        return torch.where(var == self.cfg.death_var, dead, y)


def build_model(cfg: ModelConfig) -> ForecastModel:
    """cfg(cfg.generator 포함)에 맞는 완성 모델: 공통 골격 + 등록된 연속값 generator."""
    return ForecastModel(cfg, build_generator(cfg))
