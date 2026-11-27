"""전략별 생성: importance resampling + 정합성 필터(project_plan.md 5.2의 2단계, 7장), 상태 제약 조건화.

목표 분포 p(Y | H, a) ∝ p(Y | H) · p_φ(a | H, Y)^w (w = 1이 Bayes 규칙, 평가 기본값).
1. 기반 모델 p(Y | H)에서 제안 표본 M개를 뽑는다(사례 질의 + 분류기 격자 + 첫 1시간 support_state).
2. 정합성 필터: 첫 1시간 support_state가 전략과 모순되면(a = 0인데 침습 환기 4, a = 1인데 4가 아님) 버린다.
3. 남은 표본의 가중치 p_φ(a | H, Y)^w로 N개를 복원 재표집한다.

사례별 진단:
- p_hat: p(a | H) 추정 = 제안 표본에 대한 p_φ(a | H, Y)의 평균(필터 전). positivity 확인용.
- discard: 필터로 버린 제안 표본 비율. 높으면 guidance가 약하다는 신호.
- ess: 재표집 가중치의 유효 표본 수. M의 10% 미만이면 신뢰 낮음.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ventflow.models import ProFITi, collate_examples
from ventflow.models.batch import CaseExample

from .classifier import StrategyClassifier
from .grid import GRID_HOURS, ensure_queries, grid_pairs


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
    def __init__(self, base: ProFITi, clf: StrategyClassifier, fs, variables, device: torch.device,
                 cfg: GuidanceConfig = GuidanceConfig()):
        if base.cfg.n_strategies:
            raise ValueError("guidance의 기반 모델은 전략 조건이 없는 p(Y|H) 모델이어야 한다.")
        if not clf.uses_grid or not variables:
            raise ValueError("이력만 보는 positivity 분류기 p(a|H)는 guidance에 쓸 수 없다.")
        self.base, self.clf, self.fs, self.device, self.cfg = base.eval(), clf.eval(), fs, device, cfg
        self.var_codes = [fs.out_codes[v] for v in variables]
        self.ss_code = fs.out_codes["support_state"]
        self.pairs = grid_pairs(self.var_codes) + [(1.0, self.ss_code)]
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
            a = torch.as_tensor(np.asarray(strategies[s : s + B]), device=logit.device)
            logp = StrategyClassifier.log_prob(logit, a.unsqueeze(0).expand(M, -1)).cpu().numpy()  # [M, B]
            ss1 = self.fs.to_raw("support_state", picked[..., -1].cpu().numpy())  # [M, B]
            props_np = props.cpu().numpy()
            for b, ex in enumerate(chunk):
                ab = int(a[b])
                ok = ss1[:, b] < 4 if ab == 0 else ss1[:, b] == 4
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

    def __init__(self, base: ProFITi, fs, device: torch.device, n_out: int = 100, batch_size: int = 4,
                 max_history: int | None = 1024, positivity=(0.05, 0.95)):
        if base.cfg.n_strategies:
            raise ValueError("상태 제약 조건화의 기반 모델은 전략 조건이 없는 p(Y|H) 모델이어야 한다.")
        if not base.cfg.discrete_states:
            raise ValueError("상태 제약 조건화에는 이산 상태 사슬 모델(--discrete-states)이 필요하다.")
        self.base, self.fs, self.device = base.eval(), fs, device
        self.n_out, self.batch_size, self.max_history, self.positivity = n_out, batch_size, max_history, positivity

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        for s in range(0, len(examples), self.batch_size):
            chunk = examples[s : s + self.batch_size]
            batch = collate_examples(chunk, max_queries=None, max_history=self.max_history, pad_multiple=64).to(self.device)
            a = [int(x) for x in strategies[s : s + len(chunk)]]
            allowed = torch.zeros(len(chunk), 6, dtype=torch.bool, device=self.device)
            for b, ab in enumerate(a):
                allowed[b, list(FIRST_ALLOWED[ab])] = True
            p1 = self.base.first_state_probs(batch).cpu().numpy()  # [B, 6]
            smp = self.base.sample(batch, self.n_out, generator=gen, first_allowed=allowed).cpu().numpy()  # [n, B, Q]
            for b, ex in enumerate(chunk):
                p_ext = float(p1[b, list(FIRST_ALLOWED[0])].sum() - p1[b, 5])  # 사망 제외 발관 쪽 확률
                outs.append(smp[:, b, : len(ex.query_time)])
                diags.append({"strategy": a[b], "p_extubation_given_H": p_ext,
                              "p_strategy_given_H": float(p1[b, list(FIRST_ALLOWED[a[b]])].sum()),
                              "discard_frac": 0.0, "ess": float(self.n_out), "ess_frac": 1.0, "low_ess": False,
                              "positivity_flag": not (self.positivity[0] <= p_ext <= self.positivity[1]),
                              "failed": False})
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

    def __init__(self, model: ProFITi, fs, device: torch.device, w: float, n_out: int = 100,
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

        from ventflow.generation import consistent_first_hour

        from .grid import ensure_queries

        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        self.model.cfg_w = self.w
        try:
            for s in range(0, len(examples), self.batch_size):
                chunk = examples[s : s + self.batch_size]
                a = [int(x) for x in strategies[s : s + len(chunk)]]
                prep = [ensure_queries(ex, [(1.0, self.ss_code)]) for ex in chunk]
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
                    ss1 = self.fs.to_raw("support_state", samp[:, b, prep[b][1][0]])
                    ok = consistent_first_hour(ss1, a[b])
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


class AbruptGuidedSampler:
    """분포형 급변·악화 분류기 p_φ(s | H, a)를 이용한 사후 Classifier Guidance(importance resampling).

    제안 분포(기반 생성 모델 p(Y | H, a))에서 M개 격자 표본을 뽑고, 각 표본이 실제로 보인 연속 급변 점수
    s(Y^(m))을 계산한 뒤, 분류기 목표 구간 확률 대 제안 표본의 경험적 구간 확률 비
    [p_φ(b(Y^(m)) | H, a) / q_prop(b(Y^(m)))]^w로 N개를 재표집한다.
    """

    def __init__(
        self,
        model: ProFITi,
        suite,
        abrupt_ref,
        asm,
        fs,
        device: torch.device,
        w: float = 1.0,
        n_out: int = 100,
        n_proposals: int = 200,
        batch_size: int = 4,
        max_history: int | None = 1024,
        ess_min_frac: float = 0.1,
    ):
        self.model, self.suite, self.ref, self.asm, self.fs = model.eval(), suite, abrupt_ref, asm, fs
        self.device, self.w = device, float(w)
        self.n_out, self.n_proposals = n_out, max(n_proposals, n_out)
        self.batch_size, self.max_history, self.ess_min_frac = batch_size, max_history, ess_min_frac
        self.ab_vars = tuple(abrupt_ref.vars)
        self.req_pairs = (
            [(float(h), fs.out_codes[v]) for h in range(1, abrupt_ref.hours + 1) for v in self.ab_vars]
            + [(1.0, fs.out_codes["support_state"])]
        )

    @torch.no_grad()
    def sample(self, examples: list[CaseExample], strategies, seed: int, positions=None) -> tuple[list[np.ndarray], list[dict]]:
        from dataclasses import replace
        from ventflow.features import abrupt as AB
        from ventflow.generation import consistent_first_hour

        gen = torch.Generator().manual_seed(seed)
        outs, diags = [], []
        knots = self.suite.knots
        n_bins = len(knots) - 1
        H_win = self.ref.hours
        V_ab = len(self.ab_vars)
        # 사후 guidance 대상 전체 사례의 분류기 예측을 행렬 한 번으로 미리 계산
        if positions is not None and len(positions) > 0:
            from ventflow.guidance.abrupt_classifier import extract_matrix

            X_all = extract_matrix(
                self.asm, np.asarray(positions, dtype=np.int64),
                strategies=np.asarray(strategies, dtype=np.int64),
                include_context=self.suite.include_context, desc="사후 guidance 분류기 예측",
            )
            pred_all = self.suite.predict_from_matrix(X_all)
            pre_cf_all, pre_bp_all = pred_all["clf_feat"], pred_all["bin_probs"]
        else:
            pre_cf_all = pre_bp_all = None

        for s in range(0, len(examples), self.batch_size):
            chunk = examples[s : s + self.batch_size]
            a_list = [int(x) for x in strategies[s : s + len(chunk)]]
            pos_chunk = positions[s : s + len(chunk)] if positions is not None else [None] * len(chunk)
            prep = [ensure_queries(ex, self.req_pairs) for ex in chunk]
            exs = []
            target_bins = []
            pres = []
            for local_i, ((ex_p, _), ab, p_idx) in enumerate(zip(prep, a_list, pos_chunk)):
                if p_idx is not None:
                    cf = pre_cf_all[s + local_i]
                    bp = pre_bp_all[s + local_i]
                    pre_i, _ = self.asm.abrupt_parts(int(p_idx), H_win, self.ab_vars)
                    ex_p = replace(ex_p, strategy=ab, clf_feat=cf, abrupt_cdf=bp)
                else:
                    bp = np.diff([0.0, *self.suite.thresholds * 0 + np.linspace(0.1, 0.9, n_bins - 1), 1.0])
                    pre_i = np.full((V_ab, 2), np.nan)
                    ex_p = replace(ex_p, strategy=ab)
                exs.append(ex_p)
                target_bins.append(bp)
                pres.append(pre_i)

            batch = collate_examples(exs, max_queries=None, max_history=self.max_history, pad_multiple=64).to(self.device)
            samp_chunks = [
                self.model.sample(batch, min(self.n_out, self.n_proposals - k), generator=gen).cpu()
                for k in range(0, self.n_proposals, self.n_out)
            ]
            samp = torch.cat(samp_chunks, dim=0).numpy()  # [M, B, Q_ext]
            M = samp.shape[0]

            for b, ex in enumerate(chunk):
                idx_map = prep[b][1]
                ss1 = self.fs.to_raw("support_state", samp[:, b, idx_map[-1]])
                ok = consistent_first_hour(ss1, a_list[b]) if self.model.cfg.n_strategies > 0 else np.ones(M, dtype=bool)
                grid_dict = {}
                for j, vname in enumerate(self.ab_vars):
                    cols = [idx_map[h * V_ab + j] for h in range(H_win)]
                    grid_dict[vname] = self.fs.to_raw(vname, samp[:, b, cols])
                F_gen = AB.features_grid(pres[b], grid_dict, H_win, self.ab_vars)
                s_gen = self.ref.score(F_gen, a_list[b])

                wts = np.zeros(M, dtype=np.float64)
                if ok.any():
                    valid_s = ok & np.isfinite(s_gen)
                    if valid_s.sum() >= 5:
                        sc = np.clip(s_gen[valid_s], -3.0 + 1e-6, 3.0 - 1e-6)
                        bin_idx = np.clip(np.searchsorted(knots[1:-1], sc, side="left"), 0, n_bins - 1)
                        cnt = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
                        q_prop = (cnt + 1.0) / (cnt.sum() + float(n_bins))
                        p_targ = np.clip(np.asarray(target_bins[b], dtype=np.float64), 1e-5, 1.0)
                        p_targ = p_targ / p_targ.sum()
                        ratio = np.power(p_targ[bin_idx] / q_prop[bin_idx], self.w)
                        wts[valid_s] = np.clip(ratio, 1e-4, 50.0)
                    else:
                        wts[ok] = 1.0

                ess = effective_sample_size(wts)
                q = len(ex.query_time)
                if wts.sum() > 0:
                    out = samp[resample(wts, self.n_out, gen), b, :q]
                else:
                    out = np.full((self.n_out, q), np.nan, dtype=np.float32)
                outs.append(out)
                diags.append({
                    "strategy": a_list[b],
                    "p_extubation_given_H": float("nan"),
                    "discard_frac": float(1.0 - ok.mean()),
                    "ess": ess,
                    "ess_frac": ess / M,
                    "low_ess": ess < self.ess_min_frac * M,
                    "positivity_flag": False,
                    "failed": bool(wts.sum() <= 0),
                })
        return outs, diags
