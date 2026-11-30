"""연속값 Generator의 공통 인터페이스와 등록부.

ForecastModel(models/model.py)은 이력 인코더, 상태/처치 사슬, classifier-free guidance, 생성 순서를 맡고,
연속 질의값의 학습과 생성은 여기의 ContinuousGenerator에 맡긴다. 생성기는 cfg.generator 이름으로 고른다.
[상목] 사실상 이 코드는 연속 질의값을 학습·생성하는 Flow Matching이나 Normalizing Flow를 감싼 래퍼다.

    "nf": ProFITiFlow(models/nf.py)   Conditional Triangular Normalizing Flow(ProFITi). 정확한 로그 밀도.
    "fm": FMGenerator(models/fm.py)   Conditional Flow Matching. CFM 손실, ODE 적분으로 생성.

새 생성기는 ContinuousGenerator를 상속하고 @register("이름")을 붙이면 ForecastModel을 고치지 않고 쓸 수 있다.
두 생성기가 같은 골격을 공유하므로 NF와 FM의 비교는 연속 생성기만 다른 비교다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class ContinuousGenerator(nn.Module, ABC):
    """조건 h로 continuous type의 값을 학습·생성하는 부분. ForecastModel은 이 인터페이스만 부른다.

    공통 인자: y·z [N, Q](정렬된 질의), h [N, Q, d](질의별 조건), fmask [N, Q](True = 생성기가 맡는 연속 질의),
    time·var [N, Q](질의 시각·변수 번호), anchor [N, V_out, 3](변수별 [마지막 정규화 값, log1p(경과 h), 관측 여부]).
    생성기마다 필요 없는 인자는 쓰지 않는다.
    """

    @abstractmethod
    def loss(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
             var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
             generator: torch.Generator | None = None) -> torch.Tensor:
        """사례별 학습 목적 [N]. 클수록 좋다(NF: 로그 밀도, FM: −½·CFM 손실). generator는 검증 때 난수 고정용."""

    @abstractmethod
    def decode(self, z: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
               var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
               h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
        """독립 표준 정규 z → 연속 질의 값 [N, Q]. h_null은 조건을 모두 가린 h(classifier-free guidance, 세기 w)."""

    def guidance_log_ratio(self, y: torch.Tensor, h: torch.Tensor, h_null: torch.Tensor,
                           fmask: torch.Tensor) -> torch.Tensor | None:
        """재표집형 guidance의 밀도 비 log p(y|H,c) − log p(y|H,∅) [N]. 정확한 밀도가 없으면 None."""
        return None

# GENERATORS는 register() decorator로 등록된 생성기 클래스의 이름과 클래스를 매핑하는 사전이다. build_generator()가 사용한다.
GENERATORS: dict[str, type[ContinuousGenerator]] = {}

def register(name: str):
    """생성기 클래스를 cfg.generator 이름으로 등록하는 decorator."""
    def deco(cls: type[ContinuousGenerator]) -> type[ContinuousGenerator]:
        if name in GENERATORS:
            raise ValueError(f"이미 등록된 생성기: {name}")
        GENERATORS[name] = cls
        return cls
    return deco


def build_generator(cfg) -> ContinuousGenerator:
    """cfg.generator(키가 없는 예전 체크포인트는 "nf")에 맞는 generator를 생성한다. ForecastModel은 이 함수를 부른다."""
    from . import fm, nf  # noqa: F401  (등록)

    name = getattr(cfg, "generator", "nf") # [상목] cfg에 generator 키가 없으면 "nf"를 기본으로 한다.
    if name not in GENERATORS:
        raise ValueError(f"generator: {name} (등록된 생성기: {sorted(GENERATORS)})")
    return GENERATORS[name](cfg)
