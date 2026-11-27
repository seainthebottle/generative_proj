"""검토 화면용 실제 자료 적재와 사례별 표시 자료.

표시 자료는 모델과 무관하다(원래 단위, t₀ 기준 상대 시각). 날짜·subject_id·stay_id는 화면에 넣지 않는다.
모델별 입력 조립(CaseAssembler)은 특성 공간이 같으면 한 번만 만든다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ventflow.features import transforms as TR
from ventflow.features.dataset import HISTORY_H, HORIZON_H, CaseAssembler, FeatureSpace, _Block, build_target_obs, hours
from ventflow.train import load_inputs

READY_COLS = ("ready_fio2", "ready_peep", "ready_spo2", "ready_map", "ready_vasopressor", "ready_consciousness")


def _round(var: str, x: np.ndarray) -> list[float]:
    nd = 3 if var in ("fio2", "ph") else 2
    return [round(float(v), nd) for v in x]


class ReviewContext:
    def __init__(self, m1: Path, m2: Path, seed: int = 7):
        cases, hourly, stays, obs, fio2, vent, text = load_inputs(m1, m2, None, seed)
        self.cases, self.stays, self.obs, self.hourly = cases, stays, obs, hourly
        self.target_obs = build_target_obs(obs, fio2, vent, text)
        self._asm: dict[str, CaseAssembler] = {}

        self.vars = list(TR.OUTPUT_VARS)
        self.disp = _Block.build(self.target_obs, {v: i for i, v in enumerate(self.vars)})
        self.t0h = hours(cases.t0)
        end = cases.outtime.copy()
        died = cases.death_time.notna() & (cases.death_time < end)
        end[died] = cases.death_time[died]
        self.end_h = hours(end)
        self.died = died.to_numpy()
        hs = hourly.sort_values(["case", "hour"])
        self.hourly_ss = hs.support_state.to_numpy().reshape(len(cases), -1)
        self.hourly_death = hs.death.to_numpy().reshape(len(cases), -1)

    def assembler(self, fs: FeatureSpace) -> CaseAssembler:
        key = json.dumps(fs.to_dict(), sort_keys=True, default=float)
        if key not in self._asm:
            self._asm[key] = CaseAssembler(fs, self.obs, self.target_obs, self.hourly, self.cases, self.stays)
        return self._asm[key]

    def display(self, pos: int) -> dict:
        """사례 하나의 표시 자료. 이력은 모델 입력과 같은 규칙(t₀까지 저장된 값)만 쓴다."""
        c = self.cases.iloc[pos]
        t0, end = self.t0h[pos], self.end_h[pos]
        var, t, av, val = self.disp.slice(c.stay_id)
        hist = (t >= t0 - HISTORY_H) & (t <= t0) & (av <= t0)
        fut = (t > t0) & (t <= t0 + HORIZON_H) & (t < end)
        history, actual = {}, {}
        for code, v in enumerate(self.vars):
            for name, m, dst in (("h", hist, history), ("f", fut, actual)):
                mm = m & (var == code)
                if mm.any():
                    o = np.argsort(t[mm], kind="stable")
                    dst[v] = [_round("t", (t[mm] - t0)[o]), _round(v, val[mm][o])]
        ss, dth = self.hourly_ss[pos], self.hourly_death[pos]
        obs_end = float(end - t0)
        ready = {k.removeprefix("ready_"): (None if pd.isna(c[k]) else bool(c[k])) for k in READY_COLS if k in c.index}
        pre_ctx = None
        if "sofa_total" in c.index and pd.notna(c["sofa_total"]):
            pre_ctx = {
                "sofa_total": int(round(float(c["sofa_total"]))),
                "sofa_delta_24h": int(round(float(c.get("sofa_delta_24h", 0.0)))),
                "sofa_max_48h": int(round(float(c.get("sofa_max_48h", c["sofa_total"])))),
                "subscores": {
                    k: int(round(float(c.get(f"sofa_{k}", 0.0))))
                    for k in ("resp", "cv", "renal", "cns", "coag", "liver")
                },
                "icu_los_h": round(float(c.get("icu_los_h", (c.t0 - c.intime) / pd.Timedelta(hours=1))), 1),
                "intub_h": round(float(c.get("intub_elapsed_h", (c.t0 - c.vent_start) / pd.Timedelta(hours=1))), 1),
                "cum_imv_h": round(float(c.get("cum_imv_h", (c.t0 - c.vent_start) / pd.Timedelta(hours=1))), 1),
                "pre_intub_h": round(float(c.get("pre_intub_icu_h", max(0.0, (c.vent_start - c.intime) / pd.Timedelta(hours=1)))), 1),
                "prior_imv": int(c.get("prior_imv_episodes", 0)),
            }
        out_disp = {
            "observed": int(c.action),
            "history": history,
            "actual": actual,
            "actual_support": [int(x) if x >= 0 else None for x in ss],
            "actual_death": [int(x) if x >= 0 else None for x in dth],
            "obs_end_h": round(obs_end, 2) if obs_end < HORIZON_H else None,
            "obs_end_reason": ("사망" if self.died[pos] else "ICU 퇴실") if obs_end < HORIZON_H else None,
            "ready": ready,
        }
        if pre_ctx is not None:
            out_disp["pre_context"] = pre_ctx
        return out_disp
