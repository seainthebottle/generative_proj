"""두 run의 체크포인트에서 성분을 골라 하나의 모델로 합친다(다시 학습하지 않음).

상태·처치 사슬(ForecastModel.component_of == "path")은 --path-from run에서, 연속 변수 generator와 나머지
("flow")는 --flow-from run에서 가져온다. 두 성분은 매개변수를 공유하지 않고 학습 손실이 두 성분의 합이므로
서로의 기울기에 영향을 주지 않는다(models/training.py의 fit이 성분별 epoch 선택에 쓰는 성질). 그래서 같은
구조 설정·특성 공간으로 학습한 두 run의 성분을 합친 모델은 각 성분을 따로 학습한 것과 같다.

    python scripts/compose_checkpoint.py --path-from strategy_v18 --flow-from strategy_v19 --run strategy_v20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ventflow.models import ForecastModel, build_model  # noqa: E402
from ventflow.models.config import ModelConfig  # noqa: E402
from ventflow.models.training import ARCHITECTURE, is_model_checkpoint  # noqa: E402


def compose(path_payload: dict, flow_payload: dict, *, allow_generator_change: bool = False) -> dict:
    """path_payload의 사슬 성분과 flow_payload의 흐름 성분을 합친 체크포인트 payload."""
    for p in (path_payload, flow_payload):
        if not is_model_checkpoint(p):
            raise ValueError(f"예측 모델 체크포인트가 아닙니다: architecture = {p.get('architecture')}")
    path_config = ModelConfig.from_dict(path_payload["config"]).to_dict()
    flow_model_config = ModelConfig.from_dict(flow_payload["config"])
    flow_config = flow_model_config.to_dict()
    diff = sorted(k for k in path_config if path_config[k] != flow_config[k])
    # 처치 가리기를 사용하지 않으면 묶음의 구성은 모델 동작에 영향을 주지 않는다.
    if path_config["treat_drop"] == flow_config["treat_drop"] == 0.0 and "therapy_groups" in diff:
        diff.remove("therapy_groups")
    if allow_generator_change:
        diff = [k for k in diff if k != "generator" and not k.startswith("fm_")]
    if diff:
        raise ValueError(f"구조 설정이 다릅니다: {diff}")
    fs_a = json.dumps(path_payload["extra"].get("feature_space"), sort_keys=True, default=float)
    fs_b = json.dumps(flow_payload["extra"].get("feature_space"), sort_keys=True, default=float)
    if fs_a != fs_b:
        raise ValueError("특성 공간(feature_space)이 다릅니다.")
    model = build_model(flow_model_config)
    if not model.separate_components:
        raise ValueError("상태 사슬과 흐름이 매개변수를 공유하는 모델은 합칠 수 없습니다(separate_components = False).")
    a, b = path_payload["state_dict"], flow_payload["state_dict"]
    source_path_keys = {k for k in a if ForecastModel.component_of(k) == "path"}
    target_path_keys = {k for k in b if ForecastModel.component_of(k) == "path"}
    if source_path_keys != target_path_keys or (not allow_generator_change and set(a) != set(b)):
        raise ValueError("두 체크포인트의 매개변수 이름이 호환되지 않습니다.")
    state = {k: (a[k] if ForecastModel.component_of(k) == "path" else b[k]).clone() for k in b}
    model.load_state_dict(state)  # 모양 점검
    return {"architecture": ARCHITECTURE, "config": flow_payload["config"], "state_dict": state,
            "extra": dict(flow_payload["extra"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="두 run의 사슬·흐름 성분을 합친 체크포인트")
    ap.add_argument("--path-from", required=True, help="상태·처치 사슬을 가져올 run")
    ap.add_argument("--flow-from", required=True, help="연속 변수 generator(흐름)를 가져올 run")
    ap.add_argument("--run", required=True, help="결과 run 이름(outputs/<run>/model.pt, report.json)")
    ap.add_argument("--allow-generator-change", action="store_true",
                    help="동일한 사슬과 특성 공간에서 NF/FM 설정 차이를 허용")
    args = ap.parse_args(argv)

    out_dir = PROJECT_ROOT / "outputs" / args.run
    if (out_dir / "model.pt").exists():
        raise SystemExit(f"이미 있습니다: {out_dir / 'model.pt'}")
    src = {k: PROJECT_ROOT / "outputs" / r for k, r in (("path", args.path_from), ("flow", args.flow_from))}
    pay = {k: torch.load(d / "model.pt", map_location="cpu", weights_only=False) for k, d in src.items()}
    payload = compose(pay["path"], pay["flow"], allow_generator_change=args.allow_generator_change)
    payload["extra"]["composed_from"] = {"path": args.path_from, "flow": args.flow_from}
    rep = {k: json.loads((d / "report.json").read_text(encoding="utf-8")) for k, d in src.items()}
    report = dict(rep["flow"])
    for k in [k for k in rep["path"] if k.startswith(("best_epoch_path", "best_val_nll_path", "best_val_nll_treat",
                                                       "val_nll_path", "val_nll_treat"))]:
        report[k] = rep["path"][k]
    report["composed_from"] = payload["extra"]["composed_from"]
    report["note"] = ("사슬 성분은 path 쪽 run, 흐름 성분은 flow 쪽 run의 선택 epoch 가중치. "
                      "best_val_nll(전체·전략별)은 flow 쪽 run의 값이며 합친 모델로 다시 잰 값이 아니다.")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_dir / "model.pt")
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out_dir / 'model.pt'} (사슬 {args.path_from}, 흐름 {args.flow_from})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
