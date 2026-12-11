"""모델과 무관한 생성 인터페이스.

검토 화면은 모델 내부(정규화 공간, 질의 정렬, 조건 방식)를 모른다. 모델은 다음만 제공한다.

- name, kind, info: 화면에 표시할 이름·종류·요약(학습 epoch, 검증 NLL 등).
- conditions: 생성할 수 있는 조건. p(Y | H)는 UNCONDITIONAL 하나, 전략 조건 모델이나
  guidance 모델은 EXTUBATION·MAINTAIN.
- sample(ctx, positions, grid, condition, n_samples, seed) → [B, n, T, V] 원래 단위 배열.
  격자 변수 중 모델이 내지 않는 변수는 NaN.

새 모델(guidance, Flow Matching 등)은 이 프로토콜을 구현하고 register()로 체크포인트의
architecture 값에 연결하면 export.py를 고치지 않고 화면에 나온다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol, Sequence

import numpy as np
import torch

if TYPE_CHECKING:
    from ventflow.features.dataset import FeatureSpace
    from ventflow.models import CaseExample

    from .context import ReviewContext


@dataclass(frozen=True)
class Condition:
    key: str  # 화면·파일에서 쓰는 식별자
    label: str
    strategy: int | None  # 0 발관, 1 유지, None 조건 없음


UNCONDITIONAL = Condition("unconditional", "p(Y|H)", None)
EXTUBATION = Condition("extubation", "발관", 0)
MAINTAIN = Condition("maintain", "유지", 1)


@dataclass(frozen=True)
class QueryGrid:
    """표시용 격자. times: (0, 24]의 시각(h), variables: 출력 변수 이름."""

    times: np.ndarray
    variables: tuple[str, ...]

    @classmethod
    def hourly(cls, variables: Sequence[str], horizon: int = 24) -> "QueryGrid":
        return cls(np.arange(1, horizon + 1, dtype=np.float32), tuple(variables))


class Forecaster(Protocol):
    name: str
    kind: str
    info: dict
    conditions: tuple[Condition, ...]

    def sample(
        self,
        ctx: "ReviewContext",
        positions: Sequence[int],
        grid: QueryGrid,
        condition: Condition,
        n_samples: int,
        seed: int,
    ) -> np.ndarray: ...


# ----------------------------------------------------------------------------- 등록
_LOADERS: dict[str, Callable[[Path, torch.device], Forecaster]] = {}


def register(architecture: str):
    def deco(fn: Callable[[Path, torch.device], Forecaster]):
        _LOADERS[architecture] = fn
        return fn

    return deco


CHECKPOINT_FILES = ("model.pt", "classifier.pt")  # 실행 폴더에서 찾는 순서


def load_forecaster(run_dir: Path, device: torch.device) -> Forecaster:
    """outputs/<run>/의 체크포인트(model.pt 또는 classifier.pt) architecture로 어댑터를 고른다."""
    path = next((run_dir / f for f in CHECKPOINT_FILES if (run_dir / f).exists()), None)
    if path is None:
        raise FileNotFoundError(f"체크포인트가 없습니다: {run_dir}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    arch = payload.get("architecture")
    if arch not in _LOADERS:
        raise ValueError(f"검토 화면에 등록되지 않은 모델입니다: {arch} ({run_dir})")
    return _LOADERS[arch](run_dir, device)


def _train_max_history(run_dir: Path, default: int = 1024) -> int:
    """학습 때 쓴 이력 token 상한(72시간 이력 모델은 1536). 기록이 없으면 평가 기본값."""
    p = run_dir / "report.json"
    if not p.exists():
        return default
    mh = json.loads(p.read_text(encoding="utf-8")).get("train_config", {}).get("max_history")
    return max(default, int(mh)) if mh else default


def _report_summary(run_dir: Path) -> dict:
    p = run_dir / "report.json"
    if not p.exists():
        return {}
    r = json.loads(p.read_text(encoding="utf-8"))
    out = {k: r[k] for k in ("best_epoch", "best_val_nll", "temperature", "measurement_pattern_auroc", "device") if k in r}
    if "val_metrics" in r:
        out["val_auroc"] = round(float(r["val_metrics"]["auroc"]), 3)
    if "best_val_nll" in out:
        out["best_val_nll"] = round(float(out["best_val_nll"]), 4)
    return out


# ----------------------------------------------------------------------------- ForecastModel(NF·FM)
class ModelForecaster:
    """ForecastModel 어댑터. 연속값 generator(NF = ProFITi, FM)와 무관하게 같고, kind만 generator를 표시한다."""

    @property
    def kind(self) -> str:
        return "FM" if self.model.is_fm else "NF (ProFITi)"

    def __init__(self, name: str, model, fs: "FeatureSpace", device: torch.device, info: dict | None = None,
                 batch_size: int = 16, max_history: int = 1024):
        self.name = name
        self.model = model.to(device).eval()
        self.fs = fs
        self.device = device
        self.batch_size = batch_size
        self.max_history = max_history  # 평가(ventflow.evaluate)와 같은 이력 상한
        cfg = model.cfg
        self.conditions = (UNCONDITIONAL,) if cfg.n_strategies == 0 else (EXTUBATION, MAINTAIN)
        self.info = {"generator": getattr(cfg, "generator", "nf"), "fm_noise": getattr(cfg, "fm_noise", None),
                     "sita_norm": cfg.sita_norm, "n_flow_blocks": cfg.n_flow_blocks, "d_model": cfg.d_model,
                     "discrete_states": bool(getattr(cfg, "discrete_states", False)),
                     "query_self_attn": bool(getattr(cfg, "query_self_attn", True)),
                     **(info or {})}
        from ventflow.generation import ConditionalSampler, FilterConfig

        # 전략 조건 모델은 정합성 필터(첫 1시간 support_state)를 거친다. 조건별·사례별 진단을 모아 둔다.
        self.cond = ConditionalSampler(model, fs, device, FilterConfig(batch_size=batch_size, max_history=max_history))
        self.diagnostics: dict[str, list[dict]] = {}
        from ventflow.features.abrupt import AbruptReference

        # 급변 점수 기준(급변 조건 모델만 체크포인트에 있다)
        self.abrupt_ref = AbruptReference.from_dict(getattr(fs, "abrupt", None))

    @torch.no_grad()
    def abrupt_prediction(self, examples: list["CaseExample"], strategy: int) -> np.ndarray | None:
        """급변 조건 모델이 이력만으로 예측한 급변 점수 분포 [B, 2](평균, SD). 그런 모델이 아니면 None."""
        if not getattr(self.model.cfg, "abrupt_cond", False):
            return None
        from ventflow.models import collate_examples

        out = []
        for s in range(0, len(examples), self.batch_size):
            chunk = [replace(ex, strategy=strategy) for ex in examples[s : s + self.batch_size]]
            batch = collate_examples(chunk, max_queries=None, max_history=self.max_history, pad_multiple=64).to(self.device)
            c = self.model.condition(batch)
            mem, _ = self.model._state_memory(batch, c)
            mu, sd = self.model.states.abrupt_dist(mem, batch.abrupt_pre)
            out.append(np.stack([mu.float().cpu().numpy(), sd.float().cpu().numpy()], axis=1))
        return np.concatenate(out, axis=0)

    # 실제 자료 → 사례 → 생성
    def sample(self, ctx, positions, grid, condition, n_samples, seed):
        asm = ctx.assembler(self.fs)
        examples = [asm.example(int(p), rng=None) for p in positions]
        return self.sample_examples(examples, grid, condition, n_samples, seed)

    def sample_examples(
        self,
        examples: list["CaseExample"],
        grid: QueryGrid,
        condition: Condition,
        n_samples: int,
        seed: int,
    ) -> np.ndarray:
        from ventflow.models import collate_examples

        codes = self.fs.out_codes
        cols = [j for j, v in enumerate(grid.variables) if v in codes]
        T, V = len(grid.times), len(grid.variables)
        qt = np.tile(grid.times, len(cols)).astype(np.float32)
        qv = np.repeat([codes[grid.variables[j]] for j in cols], T).astype(np.int64)
        out = np.full((len(examples), n_samples, T, V), np.nan)
        gen = torch.Generator().manual_seed(seed)
        for s in range(0, len(examples), self.batch_size):
            chunk = [
                replace(ex, query_time=qt, query_var=qv, query_value=np.zeros_like(qt),
                        strategy=ex.strategy if condition.strategy is None else condition.strategy)
                for ex in examples[s : s + self.batch_size]
            ]
            samp = self._draw(chunk, condition, n_samples, gen, seed + s)[:, :, : len(qt)]  # [n, B, Q] 정규화 값
            for k, j in enumerate(cols):
                v = grid.variables[j]
                block = samp[:, :, k * T : (k + 1) * T]
                with np.errstate(over="ignore", invalid="ignore"):
                    raw = self.fs.to_raw(v, block)
                out[s : s + len(chunk), :, :, j] = np.transpose(raw, (1, 0, 2))
        return out

    def _draw(self, chunk, condition, n_samples, gen, seed) -> np.ndarray:
        strategies = [condition.strategy] * len(chunk) if self.cond.conditional else None
        outs, diags = self.cond.sample(chunk, strategies, n_samples, seed)
        self.diagnostics.setdefault(condition.key, []).extend(diags)
        return np.stack(outs, axis=1)  # [n, B, Q]. 정합성 필터로 모자란 표본은 NaN


class PhysiologyForecaster(ModelForecaster):
    """Viewer adapter using the experiment's first-state constraint and FM guidance."""

    def __init__(self, base: ModelForecaster, classifier=None):
        super().__init__(base.name, base.model, base.fs, base.device, max_history=1536)
        self.classifier = classifier

    def _draw(self, chunk, condition, n_samples, gen, seed) -> np.ndarray:
        from ventflow.guidance.sampler import ConstrainedSampler

        sampler = ConstrainedSampler(
            self.model, self.fs, self.device, n_out=n_samples, batch_size=self.batch_size,
            max_history=self.max_history, physiology_comparison=True, classifier=self.classifier,
        )
        outs, _ = sampler.sample(chunk, [condition.strategy] * len(chunk), seed)
        return np.stack(outs, axis=1)


class GuidedForecaster(ModelForecaster):
    """p(Y|H) 기반 모델 + 전략 분류기 guidance(5.2의 2단계). 발관·유지를 각각 생성한다.

    격자 질의에 분류기 격자(hr·map·rr·spo2 1시간)와 첫 1시간 support_state가 이미 들어 있어 그대로 쓴다.
    """

    @property
    def kind(self) -> str:
        return f"{super().kind} + guidance"

    def __init__(self, name, model, fs, device, sampler, info=None):
        super().__init__(name, model, fs, device, info=info, batch_size=sampler.cfg.batch_size,
                         max_history=sampler.cfg.max_history or 1024)
        self.sampler = sampler
        self.conditions = (EXTUBATION, MAINTAIN)
        self.diagnostics: dict[str, list[dict]] = {}

    def _draw(self, chunk, condition, n_samples, gen, seed) -> np.ndarray:
        self.sampler.cfg.n_out = n_samples
        outs, diags = self.sampler.sample(chunk, [condition.strategy] * len(chunk), seed)
        self.diagnostics.setdefault(condition.key, []).extend(diags)
        return np.stack(outs, axis=1)  # [n, B, Q]


@register("strategy_classifier")
def _load_guided(run_dir: Path, device: torch.device) -> GuidedForecaster:
    from ventflow.features.dataset import FeatureSpace
    from ventflow.guidance.classifier import load_classifier
    from ventflow.guidance.sampler import GuidanceConfig, GuidedSampler
    from ventflow.models.training import load_checkpoint

    clf, payload = load_classifier(run_dir / "classifier.pt", device)
    if not clf.uses_grid:
        raise ValueError(f"{run_dir.name}은 positivity 분류기 p(a|H)다. 화면에는 --propensity로 넘긴다.")
    base_dir = run_dir.parent / payload["base_run"]
    model, extra = load_checkpoint(base_dir / "model.pt", device)
    fs = FeatureSpace.from_dict(extra["feature_space"])
    sampler = GuidedSampler(model, clf, fs, payload["variables"], device, GuidanceConfig(),
                            base_ext_weight=float(extra.get("ext_weight", 1.0)))
    info = {"base_run": payload["base_run"], **_report_summary(run_dir)}
    return GuidedForecaster(run_dir.name, model, fs, device, sampler, info=info)


@register("forecast_model")
@register("profiti")  # 예전 체크포인트 표기
def _load_model(run_dir: Path, device: torch.device) -> ModelForecaster:
    from ventflow.features.dataset import FeatureSpace
    from ventflow.models.training import load_checkpoint

    model, extra = load_checkpoint(run_dir / "model.pt", device)
    fs = FeatureSpace.from_dict(extra["feature_space"])
    return ModelForecaster(run_dir.name, model, fs, device, info=_report_summary(run_dir),
                           max_history=_train_max_history(run_dir))
