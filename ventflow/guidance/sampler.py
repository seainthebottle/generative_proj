"""전략별 생성: importance resampling + 정합성 필터(project_plan.md 5.2의 2단계, 7장), 상태 제약 조건화.

목표 분포 p(Y | H, a) ∝ p(Y | H) · p_φ(a | H, Y)^w (w = 1이 Bayes 규칙, 평가 기본값).
1. 기반 모델 p(Y | H)에서 제안 표본 M개를 뽑는다(사례 질의 + 분류기 격자 + 첫 1시간 support_state).
2. 정합성 필터: 첫 1시간 support_state가 전략과 모순되면(a = 0인데 침습 환기 4, a = 1인데 4가 아님) 버린다. +1h 사망은 두 전략 모두와 맞다.
3. 남은 표본의 가중치 p_φ(a | H, Y)^w로 N개를 복원 재표집한다.

사례별 진단:
- p_hat: p(a | H) 추정 = 제안 표본에 대한 p_φ(a | H, Y)의 평균(필터 전). positivity 확인용.
- discard: 필터로 버린 제안 표본 비율. 높으면 guidance가 약하다는 신호.
- ess: 재표집 가중치의 유효 표본 수. M의 10% 미만이면 신뢰 낮음.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from ventflow.generation import first_hour_ok, first_hour_pairs
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.batch import CaseExample

from .classifier import StrategyClassifier
from .grid import GRID_HOURS, ensure_queries, grid_pairs
from .physiology import classifier_grid_codes


@dataclass
class GuidanceConfig:
    n_proposals: int = 200
    n_out: int = 100
    w: float = 1.0  # w > 1은 분포를 좁히므로 보조 분석에만(5.2)
    ess_min_frac: float = 0.1
    positivity: tuple[float, float] = (0.05, 0.95)  # p(a=발관 | H)가 이 범위 밖이면 표시
    chunk: int = 50  # 제안 표본을 이만큼씩 생성(긴 질의 집합의 메모리)
    batch_size: int = 4
    max_history: int | None = 1024


def effective_sample_size(weights: np.ndarray) -> float:
    s = weights.sum()
    if s <= 0:
        return 0.0
    p = weights / s
    return float(1.0 / np.square(p).sum())


def resample(weights: np.ndarray, n: int, gen: torch.Generator) -> np.ndarray:
    """가중치에 비례해 n개 복원 추출한 위치."""
    p = torch.as_tensor(weights / weights.sum(), dtype=torch.float64)
    return torch.multinomial(p, n, replacement=True, generator=gen).numpy()


class GuidedSampler:
    def __init__(self, base: ForecastModel, clf: StrategyClassifier, fs, variables, device: torch.device,
                 cfg: GuidanceConfig = GuidanceConfig(), base_ext_weight: float = 1.0):
        """base_ext_weight: 기반 모델 학습 때의 발관 손실 가중(체크포인트 extra의 ext_weight).
        분류기는 실제 자료 분포에서 p(a | H, Y)를 배우고, 가중 학습한 기반은 결정별 경과 p(Y | H, a)는 같고
        p(a | H)만 발관 쪽으로 base_ext_weight배(odds) 옮긴 분포에서 제안한다. 따라서 목표
        p(Y | H, a) ∝ p_w(Y | H)·p_w(a | H, Y)를 맞추려면 분류기의 발관 odds에 base_ext_weight를 곱한다."""
        if base_ext_weight <= 0:
            raise ValueError("base_ext_weight는 0보다 커야 한다.")
        if base.cfg.n_strategies:
            raise ValueError("guidance의 기반 모델은 전략 조건이 없는 p(Y|H) 모델이어야 한다.")
        if not clf.uses_grid or not variables:
            raise ValueError("이력만 보는 positivity 분류기 p(a|H)는 guidance에 쓸 수 없다.")
        self.base, self.clf, self.fs, self.device, self.cfg = base.eval(), clf.eval(), fs, device, cfg
        self.logit_shift = -float(np.log(base_ext_weight))  # 분류기 logit은 유지(1)의 log odds
        self.var_codes = [fs.out_codes[v] for v in variables]
        self.ss_code = fs.out_codes["support_state"]
        self.first = first_hour_pairs(fs)  # +1h support_state(와 death): 정합성 필터
        self.pairs = grid_pairs(self.var_codes) + self.first
        self.T, self.V = len(GRID_HOURS), len(self.var_codes)

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        """사례별 [n_out, Q_원래] 정규화 표본(실패하면 NaN)과 진단. strategies: 사례별 0(발관)/1(유지)."""
        cfg = self.cfg
        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        for s in range(0, len(examples), cfg.batch_size):
            chunk = examples[s : s + cfg.batch_size]
            prep = [ensure_queries(ex, self.pairs) for ex in chunk]
            batch = collate_examples([p[0] for p in prep], max_queries=None, max_history=cfg.max_history,
                                     pad_multiple=64).to(self.device)
            B = len(chunk)
            ctx = self.clf.context(*self.base.encoder.encode_history(batch))  # [B, d]
            props = torch.cat([self.base.sample(batch, min(cfg.chunk, cfg.n_proposals - k), generator=gen)
                               for k in range(0, cfg.n_proposals, cfg.chunk)])  # [M, B, Q]
            M = props.shape[0]
            idx = torch.as_tensor(np.stack([p[1] for p in prep]), device=props.device)  # [B, T·V + 1]
            picked = props.gather(-1, idx.unsqueeze(0).expand(M, -1, -1))  # [M, B, T·V + 1]
            grid = picked[..., : self.T * self.V].reshape(M * B, self.T, self.V)
            logit = self.clf(ctx.unsqueeze(0).expand(M, -1, -1).reshape(M * B, -1), grid).reshape(M, B)
            logit = logit + self.logit_shift
            a = torch.as_tensor(np.asarray(strategies[s : s + B]), device=logit.device)
            logp = StrategyClassifier.log_prob(logit, a.unsqueeze(0).expand(M, -1)).cpu().numpy()  # [M, B]
            first = picked[..., self.T * self.V :].cpu().numpy()  # [M, B, 1 or 2]
            props_np = props.cpu().numpy()
            for b, ex in enumerate(chunk):
                ab = int(a[b])
                ok = first_hour_ok(self.fs, first[:, b], ab)
                p_a = np.exp(logp[:, b])
                p_ext = float(np.mean(p_a if ab == 0 else 1.0 - p_a))
                w = np.where(ok, np.exp(cfg.w * logp[:, b]), 0.0)
                ess = effective_sample_size(w)
                q = len(ex.query_time)
                if w.sum() > 0:
                    out = props_np[resample(w, cfg.n_out, gen), b, :q]
                else:
                    out = np.full((cfg.n_out, q), np.nan, dtype=np.float32)
                outs.append(out)
                diags.append({
                    "strategy": ab,
                    "p_extubation_given_H": p_ext,
                    "discard_frac": float(1.0 - ok.mean()),
                    "ess": ess,
                    "ess_frac": ess / M,
                    "low_ess": ess < cfg.ess_min_frac * M,
                    "positivity_flag": not (cfg.positivity[0] <= p_ext <= cfg.positivity[1]),
                    "failed": bool(w.sum() <= 0),
                })
        return outs, diags


# 전략별 첫 시각(+1h) 허용 상태(정합성 필터와 같은 정의). 사망(5)은 두 전략 모두 허용한다.
FIRST_ALLOWED = {0: (0, 1, 2, 3, 5), 1: (4, 5)}


class ConstrainedSampler:
    """상태 제약 조건화: p(Y | H) 모델에서 전략을 첫 시각 상태 제약으로 조건화해 뽑는다.

    전략은 첫 1시간 support_state로 정해진다(발관 = 침습 환기 아님, 유지 = 침습 환기; 정합성 필터와 같은 정의).
    이산 상태 사슬은 자기회귀이므로 첫 시각 분포를 허용 상태로 잘라 다시 정규화하고 이어 뽑으면
    p(Y | H, S_1 ∈ A_a)에서 정확히 뽑는다. 이것은 분류기 guidance의 정합성 필터(거부 표집)와 목표가 같지만
    버리는 표본이 없다. 예전 guidance가 약했던 원인(유지가 94%인 p(Y|H)에서 발관다운 제안 표본이 드묾)을 없앤다.
    분류기는 쓰지 않는다(전략이 S_1로 정해지면 p(a | H, Y)는 더할 정보가 없다).

    진단: p_extubation_given_H = p(S_1 ∈ A_0 | H)(사슬의 첫 시각 분포). positivity 확인용.
    """

    def __init__(self, base: ForecastModel, fs, device: torch.device, n_out: int = 100, batch_size: int = 4,
                 max_history: int | None = 1024, positivity=(0.05, 0.95), *,
                 physiology_comparison: bool = False, classifier=None, strength: float = 1.0):
        if base.cfg.n_strategies and not physiology_comparison:
            raise ValueError("상태 제약 조건화의 기반 모델은 전략 조건이 없는 p(Y|H) 모델이어야 한다.")
        if not base.cfg.discrete_states:
            raise ValueError("상태 제약 조건화에는 이산 상태 사슬 모델(--discrete-states)이 필요하다.")
        self.base, self.fs, self.device = base.eval(), fs, device
        self.n_out, self.batch_size, self.max_history, self.positivity = n_out, batch_size, max_history, positivity
        self.grid = grid_pairs(classifier_grid_codes(classifier, fs)) if physiology_comparison else None
        self.classifier, self.strength = classifier, strength

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        for s in range(0, len(examples), self.batch_size):
            chunk = examples[s : s + self.batch_size]
            expanded = chunk
            if self.grid is not None:
                expanded, indices = zip(*(ensure_queries(ex, self.grid) for ex in chunk))
            batch = collate_examples(expanded, max_queries=None, max_history=self.max_history, pad_multiple=64).to(self.device)
            a = [int(x) for x in strategies[s : s + len(chunk)]]
            allowed = torch.zeros(len(chunk), 6, dtype=torch.bool, device=self.device)
            for b, ab in enumerate(a):
                allowed[b, list(FIRST_ALLOWED[ab])] = True
            p1 = self.base.first_state_probs(batch).cpu().numpy()  # [B, 6]
            guidance = None
            if self.classifier is not None and self.strength:
                from .physiology import classifier_context, make_guidance

                original_indices = torch.as_tensor(np.stack(indices), device=self.device)
                sorted_indices = self.base._sort_order(batch).argsort(dim=1).gather(1, original_indices)
                guidance = make_guidance(self.classifier, sorted_indices,
                                         torch.tensor(a, device=self.device), self.strength,
                                         classifier_context(self.classifier, chunk, self.device))
            start = perf_counter()
            smp = self.base.sample(batch, self.n_out, generator=gen, first_allowed=allowed,
                                   physiology_guidance=guidance).cpu().numpy()
            generation_seconds = (perf_counter() - start) / len(chunk)
            for b, ex in enumerate(chunk):
                p_ext = float(p1[b, list(FIRST_ALLOWED[0])].sum() - p1[b, 5])  # 사망 제외 발관 쪽 확률
                outs.append(smp[:, b, : len(ex.query_time)])
                diags.append({"strategy": a[b], "p_extubation_given_H": p_ext,
                              **({"generation_seconds_per_case": generation_seconds} if self.grid is not None else {}),
                              "p_strategy_given_H": float(p1[b, list(FIRST_ALLOWED[a[b]])].sum()),
                              "discard_frac": 0.0, "ess": float(self.n_out), "ess_frac": 1.0, "low_ess": False,
                              "positivity_flag": not (self.positivity[0] <= p_ext <= self.positivity[1]),
                              "failed": False})
        return outs, diags


class SharedPathSampler:
    """공통 경로 비교: 상태·처치 경로는 결정을 입력으로 받는 모델(path_model)이 뽑고, 연속 임상 변수만 비교할 모델이 생성한다.

    결정은 첫 1시간 상태로 정해지므로, 상태 사슬에서 결정을 반영하는 정확한 classifier guidance는 첫 상태 제약과 같아져
    direct conditioning과 같은 분포를 겨냥한다(보고서 A.5). 그래서 두 방법을 같은 상태·처치 경로 위에 올려,
    결정을 연속 임상 변수 생성에 반영하는 방식만 비교한다.
    - direct conditioning: path_model 자신이 결정과 공통 경로를 조건으로 연속값을 생성한다(classifier 없음).
    - classifier guidance: 결정 없이 학습한 모델이 같은 경로를 조건으로 생성하고, 따로 학습한 생리 분류기의
      gradient를 velocity에 더한다(classifier를 주면).
    경로는 path_model의 첫 상태를 결정에 맞게 제한해 뽑는다(정합성 필터의 거부 표집과 같은 분포, 버리는 표본 없음).
    경로와 연속값의 시작 잡음은 서로 다른 난수 생성기에서 같은 seed로 뽑으므로, 모델이 달라도 사례마다 같은 경로와
    같은 잡음을 쓴다(짝지은 비교).
    """

    def __init__(self, path_model: ForecastModel, model: ForecastModel, fs, device: torch.device, n_out: int = 100,
                 batch_size: int = 4, max_history: int | None = 1024, classifier=None, strength: float = 1.0):
        for m in (path_model, model):
            if not (m.is_fm and m.cfg.discrete_states):
                raise ValueError("공통 경로 비교에는 이산 상태 사슬이 있는 FM이 필요하다.")
            if m.cfg.abrupt_cond:
                raise ValueError("공통 경로 비교는 급변 조건 모델을 지원하지 않는다.")
        if not path_model.cfg.n_strategies:
            raise ValueError("경로 모델은 결정을 입력으로 받는 모델(direct conditioning)이어야 한다.")
        if (path_model.treats is None) != (model.treats is None):
            raise ValueError("두 모델의 처치 사슬 유무가 같아야 한다.")
        if classifier is not None and model.cfg.n_strategies:
            raise ValueError("classifier guidance는 결정 없이 학습한 모델에 적용한다.")
        self.path_model, self.model, self.fs, self.device = path_model.eval(), model.eval(), fs, device
        self.n_out, self.batch_size, self.max_history = n_out, batch_size, max_history
        self.classifier, self.strength = classifier, strength
        self.grid = grid_pairs(classifier_grid_codes(classifier, fs))

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        path_gen = torch.Generator().manual_seed(seed)
        flow_gen = torch.Generator().manual_seed(seed + 1_000_003)
        outs, diags = [], []
        n = self.n_out
        for s in range(0, len(examples), self.batch_size):
            chunk = examples[s : s + self.batch_size]
            expanded, indices = zip(*(ensure_queries(ex, self.grid) for ex in chunk))
            batch = collate_examples(expanded, max_queries=None, max_history=self.max_history, pad_multiple=64).to(self.device)
            a = [int(x) for x in strategies[s : s + len(chunk)]]
            allowed = torch.zeros(len(chunk), 6, dtype=torch.bool, device=self.device)
            for b, ab in enumerate(a):
                allowed[b, list(FIRST_ALLOWED[ab])] = True
            c = self.path_model.condition(batch)
            path = self.path_model.sample_paths(batch, n, path_gen, cond=c, first_allowed=allowed)
            tpath = (self.path_model.sample_treats(batch, path, n, path_gen, cond=c)
                     if self.path_model.treats is not None else None)
            guidance = None
            if self.classifier is not None and self.strength:
                from .physiology import classifier_context, make_guidance

                original_indices = torch.as_tensor(np.stack(indices), device=self.device)
                sorted_indices = self.model._sort_order(batch).argsort(dim=1).gather(1, original_indices)
                guidance = make_guidance(self.classifier, sorted_indices,
                                         torch.tensor(a, device=self.device), self.strength,
                                         classifier_context(self.classifier, chunk, self.device))
            start = perf_counter()
            self.model.fixed_paths = (path, tpath)
            try:
                smp = self.model.sample(batch, n, generator=flow_gen, physiology_guidance=guidance).cpu().numpy()
            finally:
                self.model.fixed_paths = None
            seconds = (perf_counter() - start) / len(chunk)
            for b, ex in enumerate(chunk):
                outs.append(smp[:, b, : len(ex.query_time)])
                diags.append({"strategy": a[b], "p_extubation_given_H": float("nan"),
                              "generation_seconds_per_case": seconds, "discard_frac": 0.0, "ess": float(n),
                              "ess_frac": 1.0, "low_ess": False, "positivity_flag": False, "failed": False})
        return outs, diags


class CFGSampler:
    """정규화 흐름(NF)의 classifier-free guidance: 정확한 밀도 비로 importance resampling.

    목표: p_w(Y_연속 | H, c) ∝ p(Y_연속 | H, c)^w · p(Y_연속 | H, ∅)^(1−w), c = (전략 a, 상태 경로 S, 처치 경로 T).
    상태·처치 경로는 전략 조건 사슬에서 그대로 뽑고, 연속값만 기울인다.
    1. 전략 조건 모델에서 제안 표본 M개(경로 + 연속값)를 뽑는다. 제안 분포는 p(Y_연속 | H, c)다.
    2. 표본마다 흐름의 정확한 로그 밀도(논문 식 3)로 r = log p(Y_연속|H,c) − log p(Y_연속|H,∅)를 계산한다
       (같은 모델이 cfg_drop 학습으로 두 조건부를 함께 배웠다).
    3. 가중치 exp((w − 1)·r)로 N개를 복원 재표집한다. 이것은 목표 분포에 대한 정확한 importance weight다
       (제안 p_c, 목표 ∝ p_c^w p_∅^(1−w) ⇒ 비 = (p_c / p_∅)^(w−1)). 첫 시각 상태가 전략과 모순인 표본은 버린다.
    밀도 비 p(Y|H,c)/p(Y|H,∅) = p(c|H,Y)/p(c|H)이므로 모델 자신이 암묵적 분류기다(Ho & Salimans, 2022).
    FM의 속도 결합은 이 분포의 근사지만, 여기서는 표본 수가 늘면 정확하다.

    진단: ess(재표집 가중치의 유효 표본 수), log_ratio_sd(r의 사례 안 표준편차: 클수록 가중치가 쏠린다).
    """

    def __init__(self, model: ForecastModel, fs, device: torch.device, w: float, n_out: int = 100,
                 n_proposals: int = 200, batch_size: int = 4, max_history: int | None = 1024,
                 ess_min_frac: float = 0.1):
        if model.is_fm:
            raise ValueError("FM은 속도 결합으로 guidance한다(model.cfg_w). CFGSampler는 NF 전용이다.")
        if model.cfg.n_strategies == 0 or model.encoder.strategy_null is None:
            raise ValueError("NF classifier-free guidance에는 --cfg-drop으로 학습한 전략 조건 모델이 필요하다.")
        if not model.cfg.discrete_states:
            raise ValueError("NF classifier-free guidance에는 이산 상태 사슬 모델이 필요하다.")
        self.model, self.fs, self.device, self.w = model.eval(), fs, device, float(w)
        self.n_out, self.n_proposals, self.batch_size = n_out, max(n_proposals, n_out), batch_size
        self.max_history, self.ess_min_frac = max_history, ess_min_frac
        self.ss_code = fs.out_codes["support_state"]

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        from dataclasses import replace


        from .grid import ensure_queries

        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        self.model.cfg_w = self.w
        try:
            for s in range(0, len(examples), self.batch_size):
                chunk = examples[s : s + self.batch_size]
                a = [int(x) for x in strategies[s : s + len(chunk)]]
                prep = [ensure_queries(ex, first_hour_pairs(self.fs)) for ex in chunk]
                exs = [replace(p[0], strategy=ab) for p, ab in zip(prep, a)]
                batch = collate_examples(exs, max_queries=None, max_history=self.max_history,
                                         pad_multiple=64).to(self.device)
                samp, lr = [], []
                for k in range(0, self.n_proposals, self.n_out):  # 생성 한 번의 메모리를 평소(표본 n_out)와 같게
                    samp.append(self.model.sample(batch, min(self.n_out, self.n_proposals - k), generator=gen).cpu())
                    lr.append(self.model.last_log_ratio.cpu())
                samp = torch.cat(samp).numpy()  # [M, B, Q]
                lr = torch.cat(lr).double().numpy()  # [M, B]
                M = samp.shape[0]
                for b, ex in enumerate(chunk):
                    ok = first_hour_ok(self.fs, samp[:, b, prep[b][1]], a[b])
                    logw = (self.w - 1.0) * lr[:, b]
                    wts = np.zeros(M)
                    if ok.any():
                        wts[ok] = np.exp(logw[ok] - logw[ok].max())
                    ess = effective_sample_size(wts)
                    q = len(ex.query_time)
                    if wts.sum() > 0:
                        out = samp[resample(wts, self.n_out, gen), b, :q]
                    else:
                        out = np.full((self.n_out, q), np.nan, dtype=np.float32)
                    outs.append(out)
                    diags.append({
                        "strategy": a[b],
                        "p_extubation_given_H": float("nan"),
                        "discard_frac": float(1.0 - ok.mean()),
                        "ess": ess,
                        "ess_frac": ess / M,
                        "low_ess": ess < self.ess_min_frac * M,
                        "log_ratio_mean": float(lr[ok, b].mean()) if ok.any() else float("nan"),
                        "log_ratio_sd": float(lr[ok, b].std()) if ok.any() else float("nan"),
                        "positivity_flag": False,
                        "failed": bool(wts.sum() <= 0),
                    })
        finally:
            self.model.cfg_w = 1.0
        return outs, diags
