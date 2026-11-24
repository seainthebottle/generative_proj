"""테스트 전용 합성 입력. 형식만 실제와 같고 값은 가짜다(project_plan.md 10.2).

학습·평가에는 쓰지 않는다(2.1: 합성 자료로 대체하지 않는다).
"""

from __future__ import annotations

import numpy as np

from ventflow.models import CaseExample, ProFITiConfig

N_HIST_VARS = 6
N_OUT_VARS = 4
N_HIST_FEATS = 2
N_STATIC = 3
STATIC_CATS = (2, 3)


def small_config(**overrides) -> ProFITiConfig:
    base = dict(
        n_hist_vars=N_HIST_VARS,
        n_out_vars=N_OUT_VARS,
        n_hist_feats=N_HIST_FEATS,
        n_static=N_STATIC,
        static_cat_cardinalities=STATIC_CATS,
        d_model=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dim_ff=64,
        dropout=0.0,
        n_flow_blocks=2,
        d_attn=16,
    )
    base.update(overrides)
    return ProFITiConfig(**base)


def make_examples(n: int, seed: int = 0, n_queries: tuple[int, int] = (5, 40)) -> list[CaseExample]:
    """출력 값이 사례별 수준(anchor로 드러남)과 공통 추세를 따르는 합성 사례."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        level = rng.normal(0, 1, N_OUT_VARS)
        drift = rng.normal(0, 0.5)
        strategy = int(rng.integers(0, 2))

        n_hist = int(rng.integers(3, 30))
        hist_var = rng.integers(1, N_HIST_VARS + 1, n_hist)
        hist_value = np.where(
            hist_var <= N_OUT_VARS,
            level[np.clip(hist_var - 1, 0, N_OUT_VARS - 1)] + rng.normal(0, 0.2, n_hist),
            rng.normal(0, 1, n_hist),
        )
        hist_feat = rng.normal(0, 1, (n_hist, N_HIST_FEATS))

        anchor = np.stack([level + rng.normal(0, 0.1, N_OUT_VARS), np.full(N_OUT_VARS, 0.5), np.ones(N_OUT_VARS)], -1)

        nq = int(rng.integers(*n_queries))
        qt = rng.uniform(0.25, 24.0, nq)
        qv = rng.integers(0, N_OUT_VARS, nq)
        shift = (drift + 0.5 * (strategy - 0.5)) * qt / 24.0
        qy = level[qv] + shift + rng.normal(0, 0.15, nq)

        out.append(
            CaseExample(
                hist_var=hist_var.astype(np.int64),
                hist_value=hist_value.astype(np.float32),
                hist_feat=hist_feat.astype(np.float32),
                static=rng.normal(0, 1, N_STATIC).astype(np.float32),
                static_cat=np.array([rng.integers(0, c) for c in STATIC_CATS], dtype=np.int64),
                anchor=anchor.astype(np.float32),
                query_time=qt.astype(np.float32),
                query_var=qv.astype(np.int64),
                query_value=qy.astype(np.float32),
                strategy=strategy,
                group_id=i,
            )
        )
    return out
