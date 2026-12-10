"""처치 채널 자료(data/therapy.py): 구간 적분, 범주, 사례별 채널. 합성 자료만 쓴다."""

import numpy as np
import pandas as pd
import pytest

from ventflow.data import therapy as TH


def test_integrator_spreads_amount_and_bolus():
    # 0–2시 200 mL(시간당 100), 3.5시 순간 투여 50 mL
    it = TH.Integrator(np.array([0.0]), np.array([2.0]), np.array([100.0]), np.array([3.5]), np.array([50.0]))
    v = it.window(np.array([-1.0, 0.0, 1.5, 3.0]), np.array([0.0, 1.0, 2.5, 4.0]))
    assert np.allclose(v, [0.0, 100.0, 50.0, 50.0])


def test_binned_kinds():
    ch = {c.name: c for c in TH.CHANNELS}
    assert list(TH.binned(ch["fio2"], [0.21, 0.4, 0.45, 0.9, np.nan])) == [0, 1, 2, 5, -1]
    assert list(TH.binned(ch["fluid"], [0.0, 30.0, 151.0, 900.0])) == [0, 1, 3, 4]
    assert list(TH.binned(ch["fio2"], np.array([0.3, 0.4, 0.6], dtype=np.float32))) == [0, 1, 3]  # float32 경계값
    assert list(TH.binned(ch["peep"], [5.0, 10.0, 20.0])) == [1, 3, 4]
    assert list(TH.binned(ch["sed"], [0.0, 0.2])) == [0, 1]
    assert TH.SIZES == tuple(c.size for c in TH.CHANNELS) and all(s >= 2 for s in TH.SIZES)


def test_channel_indices():
    assert TH.channel_indices("oxygen") == (TH.CHANNEL_NAMES.index("fio2"), TH.CHANNEL_NAMES.index("peep"))
    assert TH.channel_indices("all") == tuple(range(len(TH.CHANNELS)))
    assert TH.channel_indices("fluid,sed") == tuple(sorted((TH.CHANNEL_NAMES.index("fluid"), TH.CHANNEL_NAMES.index("sed"))))
    assert TH.channel_indices(None) == ()
    with pytest.raises(ValueError):
        TH.channel_indices("blood")


def test_case_channels_states_locf_and_death():
    T = pd.Timestamp("2150-01-01")
    cases = pd.DataFrame({"stay_id": [1], "t0": [T + pd.Timedelta(hours=10)]})
    h = lambda x: TH.hours_of(np.array([T + pd.Timedelta(hours=x)], dtype="datetime64[ns]"))[0]  # noqa: E731
    states = np.full((1, 25), 4)
    states[0, 3:] = 1  # 3시부터 저유량 산소
    death = np.zeros((1, 25), dtype=int)
    death[0, 20:] = 1
    samples = {c: {} for c in ("peep", "ps", "rr_set", "vt_set")}
    samples["peep"] = {1: (np.array([h(9.5)]), np.array([10.0]))}
    samples["fio2"] = {1: (np.array([h(9.0), h(13.5)]), np.array([0.5, 0.3]))}
    rates = {"fluid": {1: TH.Integrator(np.array([h(10.0)]), np.array([h(12.0)]), np.array([100.0]),
                                        np.zeros(0), np.zeros(0))},
             "vaso": {}, "sed": {}, "nmb": {}}
    out = TH.case_channels(cases, states, death, samples, rates)
    k = {n: i for i, n in enumerate(TH.CHANNEL_NAMES)}
    assert out.shape == (1, 25, len(TH.CHANNELS))
    assert out[0, 0, k["peep"]] == 3 and out[0, 2, k["peep"]] == 3  # 10 → (8, 12] 구간, 4시간 안 LOCF
    assert out[0, 3, k["peep"]] == 0  # 침습 환기가 아니면 해당 없음
    assert out[0, 0, k["fio2"]] == 2 and out[0, 4, k["fio2"]] == 0  # 0.5, 그리고 13.5시 0.3
    assert out[0, 1, k["fluid"]] == 2 and out[0, 3, k["fluid"]] == 0  # 시간당 100 mL → (50, 150]
    assert out[0, 0, k["ps"]] == 0  # 환기 중 모드에 따른 설정(ps)이 기록 없음 → 0(설정 없음)
    assert out[0, 1, k["fio2"]] == 2  # 0.5 그대로(경계값)
    assert (out[0, 20:] == -1).all()  # 사망 뒤
