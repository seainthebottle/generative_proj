import importlib.util
from pathlib import Path

import pytest
import torch

from .test_states import V4, _model

_spec = importlib.util.spec_from_file_location(
    "compose_checkpoint", Path(__file__).resolve().parents[1] / "scripts" / "compose_checkpoint.py")
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


def _payload(m):
    return {"architecture": "profiti", "config": m.cfg.to_dict(),
            "state_dict": {k: v.clone() for k, v in m.state_dict().items()}, "extra": {"feature_space": {"a": 1}}}


def test_compose_takes_path_and_flow_components():
    a, b = _model(seed=0, **V4), _model(seed=1, **V4)
    out = cc.compose(_payload(a), _payload(b))
    sa, sb = a.state_dict(), b.state_dict()
    n_path = 0
    for k, v in out["state_dict"].items():
        src = sa if a.component_of(k) == "path" else sb
        assert torch.equal(v, src[k]), k
        n_path += a.component_of(k) == "path"
    assert 0 < n_path < len(sb)


def test_compose_rejects_mismatch():
    a = _model(seed=0, **V4)
    with pytest.raises(ValueError):
        cc.compose(_payload(a), _payload(_model(seed=0, **V4, d_model=48)))  # 구조 설정이 다름
    p = _payload(a)
    p["extra"]["feature_space"] = {"a": 2}
    with pytest.raises(ValueError):
        cc.compose(_payload(a), p)  # 특성 공간이 다름
    shared = _model(seed=0)  # 사슬이 공유 인코더를 씀
    with pytest.raises(ValueError):
        cc.compose(_payload(shared), _payload(shared))
