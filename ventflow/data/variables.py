"""관측 변수 정의: 이름, 출처 itemid, 단위 변환, 허용 범위(project_plan.md 2.4, 4.1, 4.4).

허용 범위는 기록 오류(단위 혼동, 0 입력 등)를 거르는 생리적 한계다. 정규화 중심/척도와는 다르며,
학습 자료에서 정한다는 4.1의 규칙은 중심/척도에 대한 것이다. 범위 밖 값의 비율은 집계로 보고한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Variable:
    name: str
    source: str  # "chart" | "lab"
    itemids: tuple[int, ...]
    lo: float | None = None
    hi: float | None = None
    convert: dict[int, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)
    arterial_only: bool = False  # 혈액가스: 같은 검체의 Specimen Type(52033)이 동맥혈인 것만
    text: bool = False  # 범주 기록(값은 문자열)
    # 범주 기록을 순서 점수로 바꿔 수치 관측(obs_chart)으로 쓴다. 키는 앞뒤 공백을 뗀 기록값. 없는 값은 버리고 집계한다.
    text_map: dict[str, float] | None = None


def _f_to_c(v):
    return (v - 32.0) * 5.0 / 9.0


def _fio2_fraction(v):
    return np.where(v > 1.0, v / 100.0, v)


VARIABLES: list[Variable] = [
    # 생리
    Variable("hr", "chart", (220045,), 0, 300),
    Variable("map", "chart", (220052, 220181, 225312), 10, 250),
    Variable("rr", "chart", (220210,), 0, 80),
    Variable("respiratory_rate_total", "chart", (224690,), 0, 80),
    Variable("respiratory_rate_spontaneous", "chart", (224689,), 0, 80),
    Variable("temperature", "chart", (223762, 223761), 25, 45, convert={223761: _f_to_c}),
    Variable("spo2", "chart", (220277,), 1, 100),
    # 혈액가스·검사(hosp.labevents)
    Variable("ph", "lab", (50820,), 6.5, 8.0, arterial_only=True),
    Variable("paco2", "lab", (50818,), 5, 200, arterial_only=True),
    Variable("pao2", "lab", (50821,), 10, 800, arterial_only=True),
    Variable("lactate", "lab", (50813,), 0.1, 30),
    Variable("creatinine", "lab", (50912,), 0.1, 25),
    Variable("wbc", "lab", (51301, 51300), 0.01, 500),
    Variable("hb", "lab", (51222,), 1, 25),
    Variable("bicarbonate", "lab", (50882,), 2, 60),
    # SOFA 구성 검사(혈소판·빌리루빈)와 혈당
    Variable("platelets", "lab", (51265,), 1, 2000),
    Variable("bilirubin", "lab", (50885,), 0.05, 80),
    Variable("glucose", "lab", (50931, 50809), 10, 2000),
    # 환기 설정
    Variable("fio2", "chart", (223835,), 0.21, 1.0, convert={223835: _fio2_fraction}),
    Variable("peep", "chart", (220339,), 0, 40),
    Variable("peep_total", "chart", (224700,), 0, 50),
    Variable("respiratory_rate_set", "chart", (224688,), 0, 80),
    Variable("pressure_support", "chart", (224701,), 0, 60),
    Variable("pressure_control", "chart", (227187, 229663), 0, 80),
    Variable("tidal_volume_set", "chart", (224684,), 0, 2000),
    # 호흡 관측
    Variable("tidal_volume_observed", "chart", (224685,), 0, 2000),
    Variable("tidal_volume_spontaneous", "chart", (224686,), 0, 2000),
    Variable("minute_volume", "chart", (224687,), 0, 50),
    # 의식
    Variable("gcs_motor", "chart", (223901,), 1, 6),
    Variable("rass", "chart", (228096,), -5, 4),
    # 산소
    Variable("oxygen_flow", "chart", (223834,), 0, 80),
    Variable("oxygen_flow_additional", "chart", (227287,), 0, 80),
    # 기도(4.1). 범주 기록을 순서 점수로(클수록 기도 보호가 약하거나 분비물이 많음). SBT·NIF는 쓰지 않는다(4.1).
    Variable("cough_reflex", "chart", (223905,), text_map={"Intact": 0, "Impaired": 1, "Absent": 2}),
    Variable("cough_effort", "chart", (223991,), text_map={"Strong": 0, "Weak": 1, "None": 2}),
    Variable("sputum_amount", "chart", (224373,),
             text_map={"None": 0, "Scant": 1, "Small": 2, "Moderate": 3, "Copious": 4}),
    Variable("sputum_consistency", "chart", (224369,),
             text_map={"Thin": 0, "Frothy": 0, "Thick": 1, "Tenacious": 2, "Plug": 2}),
    Variable("subglottal_suction", "chart", (226169,), text_map={"0": 0, "1": 1}),
    # 범주 기록(support_state·FiO₂ 환산·환기 모드에 쓴다)
    Variable("o2_device", "chart", (226732,), text=True),
    Variable("ventilator_mode", "chart", (223849, 229314), text=True),
]

BY_NAME = {v.name: v for v in VARIABLES}
SPECIMEN_TYPE_ITEM = 52033
ARTERIAL_SPECIMEN = "ART."


def chart_itemids() -> list[int]:
    return sorted({i for v in VARIABLES if v.source == "chart" for i in v.itemids})


def lab_itemids() -> list[int]:
    return sorted({i for v in VARIABLES if v.source == "lab" for i in v.itemids} | {SPECIMEN_TYPE_ITEM})


def itemid_to_variable(source: str) -> dict[int, str]:
    return {i: v.name for v in VARIABLES if v.source == source for i in v.itemids}
