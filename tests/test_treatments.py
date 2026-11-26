import numpy as np
import pandas as pd

from ventflow.data.treatments import case_bits, merged_intervals, overlaps, stay_hourly_obs, unpack_bits

T = pd.Timestamp("2150-01-01 00:00")
H = pd.Timedelta(hours=1)


def _iv(rows):
    df = pd.DataFrame(rows, columns=["stay_id", "starttime", "endtime"])
    for c in ("starttime", "endtime"):
        df[c] = df[c].astype("datetime64[ns]")
    return merged_intervals(df)


def test_merge_and_overlap_windows():
    iv = _iv([(1, T, T + 2 * H), (1, T + 1.5 * H, T + 3 * H), (1, T + 10 * H, T + 10.5 * H)])
    s, e = iv[1]
    assert len(s) == 2 and e[0] == (T + 3 * H).value  # 앞 두 구간은 합쳐진다
    ns = lambda t: np.array([pd.Timestamp(x).value for x in t])  # noqa: E731
    lo, hi = ns([T - H, T + 3 * H, T + 9 * H, T + 10.5 * H]), ns([T, T + 4 * H, T + 10 * H, T + 11 * H])
    # (T−1h, T]: 시작이 T라 겹치지 않음, (3h, 4h]: 끝이 3h라 겹치지 않음, (9h, 10h]: 시작 10h라 아님, (10.5h, 11h]: 끝 10.5h라 아님
    assert overlaps(iv[1], lo, hi).tolist() == [False, False, False, False]
    assert overlaps(iv[1], ns([T + 2.9 * H]), ns([T + 3.9 * H])).tolist() == [True]
    assert not overlaps(None, lo, hi).any()


def test_case_bits_and_unpack():
    iv = _iv([(1, T + 0.5 * H, T + 2.2 * H)])
    cases = pd.DataFrame({"stay_id": [1, 2], "t0": pd.to_datetime([T, T]).astype("datetime64[ns]")})
    b = case_bits(cases, iv)
    on = unpack_bits(b)
    assert on.shape == (2, 25)
    assert on[0, :5].tolist() == [0, 1, 1, 1, 0]  # (−1,0]: 아님, (0,1]·(1,2]·(2,3]: 겹침
    assert on[1].sum() == 0


def test_stay_hourly_obs():
    iv = _iv([(1, T + 1.5 * H, T + 2.5 * H)])
    stays = pd.DataFrame({"stay_id": [1], "intime": [T], "outtime": [T + 4 * H]})
    o = stay_hourly_obs(stays, iv, "tx_sedation")
    assert o.value.tolist() == [0.0, 1.0, 1.0, 0.0] and (o.charttime == o.available_time).all()
