"""변수 유형별 변환, dequantization, 중심/척도(project_plan.md 4.1).

- 변환: identity / log / slog1p(sign·log1p|x|) / logit(구간 [lo, hi]) / ordinal / binary.
- dequantization: 생성 대상(출력)에만, 학습 시에만 균일 잡음. 입력에는 쓰지 않는다.
  - 정수로 기록된 연속값(hr, map, rr, spo2): 폭 1([값 − 0.5, 값 + 0.5)). 실제 값이 그 안 어딘가에 있다.
  - 이산 출력(death, support_state, rass, gcs_motor): 폭 0.5([값 − 0.25,값 + 0.25)). 출력은 반올림하므로
    폭 1이면 흐름이 범주 경계(±0.5)를 부드럽게 근사하면서 질량이 이웃 범주로 넘어간다. 첫 평가에서 매시간
    약 4–5%의 표본이 death 1로 넘어가, 사망 단조(4.4)를 적용하면 24시간 사망 예측이 70%대가 됐다.
    폭을 줄이면 경계와 반올림 기준 사이에 0.25의 여유가 생긴다.
- 중심/척도: 변환한 값의 중앙값과 IQR / 1.349. 학습 분할 자료만 쓴다. 척도가 0이면 1. binary는 적용하지 않는다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

LOGIT_EPS = 1e-3
DISCRETE_DQ_WIDTH = 0.5  # 이산 출력(반올림하는 출력)의 dequantization 폭  # 11.3: 경계값 비율을 보고 조정한다


@dataclass(frozen=True)
class Transform:
    kind: str  # identity | log | slog1p | logit | ordinal | binary
    lo: float = 0.0
    hi: float = 1.0
    dequantize: bool = False  # 출력일 때 학습 시 균일 잡음
    dq_width: float = 1.0  # 잡음 폭: [값 − 폭/2, 값 + 폭/2)
    vmin: float | None = None  # 출력 후처리 범위(ordinal 반올림 등)
    vmax: float | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.kind in ("identity", "ordinal", "binary"):
            return x
        if self.kind == "log":
            return np.log(np.clip(x, 1e-6, None))
        if self.kind == "slog1p":
            return np.sign(x) * np.log1p(np.abs(x))
        if self.kind == "logit":
            u = np.clip((x - self.lo) / (self.hi - self.lo), LOGIT_EPS, 1 - LOGIT_EPS)
            return np.log(u) - np.log1p(-u)
        raise ValueError(self.kind)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if self.kind in ("identity", "ordinal", "binary"):
            x = z
        elif self.kind == "log":
            x = np.exp(z)
        elif self.kind == "slog1p":
            x = np.sign(z) * np.expm1(np.abs(z))
        elif self.kind == "logit":
            x = self.lo + (self.hi - self.lo) / (1 + np.exp(-z))
        else:
            raise ValueError(self.kind)
        if self.kind in ("ordinal", "binary"):
            x = np.round(x)
        if self.vmin is not None or self.vmax is not None:
            x = np.clip(x, self.vmin, self.vmax)
        return x

    def to_dict(self):
        return asdict(self)


@dataclass
class Scaler:
    center: float = 0.0
    scale: float = 1.0
    apply: bool = True

    @classmethod
    def fit(cls, z: np.ndarray, apply: bool = True) -> "Scaler":
        z = np.asarray(z, dtype=np.float64)
        z = z[np.isfinite(z)]
        if not apply or len(z) == 0:
            return cls(0.0, 1.0, apply)
        q25, q50, q75 = np.percentile(z, [25, 50, 75])
        scale = (q75 - q25) / 1.349
        return cls(float(q50), float(scale) if scale > 0 else 1.0, True)

    def __call__(self, z):
        return (np.asarray(z) - self.center) / self.scale if self.apply else np.asarray(z)

    def inverse(self, y):
        return np.asarray(y) * self.scale + self.center if self.apply else np.asarray(y)


# ----------------------------------------------------------------------------- 변수별 변환
_ID = Transform("identity")
_INT_RECORDED = Transform("identity", dequantize=True, vmin=0)

HIST_TRANSFORMS: dict[str, Transform] = {
    "lactate": Transform("log"),
    "creatinine": Transform("log"),
    "wbc": Transform("log"),
    "spo2": Transform("logit", lo=0.0, hi=100.5),
    "fio2": Transform("logit", lo=0.21, hi=1.0),
    "oxygen_flow": Transform("slog1p"),
    "oxygen_flow_additional": Transform("slog1p"),
    "minute_volume": Transform("identity"),
    # 유도 지표(features/derived.py, strategy_v8). 모두 양수이고 꼬리가 길다
    "pf_ratio": Transform("log"),
    "sf_ratio": Transform("log"),
    "rox": Transform("log"),
    "ve_corr": Transform("log"),
    "f_vt": Transform("log"),
    # 추가 입력(train --more-inputs)
    "platelets": Transform("log"),
    "bilirubin": Transform("log"),
    "glucose": Transform("log"),
    "urine_output": Transform("slog1p"),
    "tx_fluid": Transform("slog1p"),
    "tx_vaso_dose": Transform("slog1p"),
    "rsbi": Transform("log"),
}

# 출력 14개(4.4, 5.2). 순서가 출력 변수 번호다.
OUTPUT_TRANSFORMS: dict[str, Transform] = {
    "hr": _INT_RECORDED,
    "map": _INT_RECORDED,
    "rr": _INT_RECORDED,
    "temperature": Transform("identity", vmin=0),
    "ph": Transform("identity", vmin=0),
    "paco2": Transform("identity", vmin=0),
    "lactate": Transform("log"),
    # SpO₂: 정수 기록, ±0.5 잡음 뒤 [0, 100.5] logit. 출력은 반올림 없이 [0, 100]로 제한한다.
    "spo2": Transform("logit", lo=0.0, hi=100.5, dequantize=True, vmin=0, vmax=100),
    "fio2": Transform("logit", lo=0.21, hi=1.0),
    "pao2": Transform("identity", vmin=0),
    "rass": Transform("ordinal", dequantize=True, dq_width=DISCRETE_DQ_WIDTH, vmin=-5, vmax=4),
    "gcs_motor": Transform("ordinal", dequantize=True, dq_width=DISCRETE_DQ_WIDTH, vmin=1, vmax=6),
    "support_state": Transform("ordinal", dequantize=True, dq_width=DISCRETE_DQ_WIDTH, vmin=0, vmax=4),
    "death": Transform("binary", dequantize=True, dq_width=DISCRETE_DQ_WIDTH, vmin=0, vmax=1),
}
OUTPUT_VARS = list(OUTPUT_TRANSFORMS)


def hist_transform(name: str) -> Transform:
    return HIST_TRANSFORMS.get(name, _ID)


def dequantize(x: np.ndarray, t: Transform, rng: np.random.Generator) -> np.ndarray:
    if not t.dequantize:
        return x
    h = t.dq_width / 2
    return x + rng.uniform(-h, h, size=np.shape(x))
