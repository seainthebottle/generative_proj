"""보고서 부록 A(각주를 단 핵심 코드)를 소스에서 뽑아 docs/appendix_code.md로 만든다.

코드는 저장소의 현재 소스를 그대로 옮기고(ast로 함수·클래스 범위를 찾음), 각 묶음 앞에 보고서 본문과 이어 주는
각주를 단다. 코드 안의 주석·docstring도 구현 의도를 설명하는 각주 역할을 한다.

    python scripts/build_code_appendix.py
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (제목, 파일, [이름 또는 "Class.method"], 각주)
ITEMS = [
    ("원소별 조건부 affine 변환(EL)", "ventflow/models/profiti.py", ["ConditionalAffine"],
     "ProFITi 논문 식 14. 질의마다 조건 h에서 배율·이동을 만들어 y를 변환한다. 로그 배율을 tanh로 ±3 안에 묶어 역변환이 안정되게 했다."),
    ("SITA: 정렬된 질의 위의 하삼각 어텐션", "ventflow/models/profiti.py", ["SITA"],
     "논문 식 8–10. 하삼각 행렬이라 행렬식은 대각의 곱, 역변환은 전진 대입이다. 이 연구는 비대각 합을 대각의 ρ = 0.9배 미만으로 묶어(행 대각 우세), 학습 때보다 긴 생성 질의에서도 역변환이 폭주하지 않게 했다(보고서 §3 표)."),
    ("Shiesh 활성화", "ventflow/models/profiti.py", ["_shiesh_core", "_shiesh_log_derivative", "Shiesh"],
     "논문 식 12–13. ODE ∂v/∂τ = tanh(b·v)의 해로 만든 가역·전사 활성화. 역함수와 로그 미분이 닫힌 꼴이라 정확한 로그우도에 그대로 들어간다."),
    ("조건부 삼각 흐름(profiti-block을 쌓은 f⁻¹)", "ventflow/models/profiti.py", ["ConditionalTriangularFlow"],
     "논문 식 15. affine → SITA → Shiesh 블록을 쌓고 끝에 affine을 하나 더 두며, forward는 z와 로그 행렬식을, inverse는 생성 방향을 낸다."),
    ("로그우도의 분해와 정확한 흐름 밀도", "ventflow/models/profiti.py",
     ["ProFITi.log_prob_parts", "ProFITi._flow_log_density"],
     "보고서 §3의 분해 log p(Y|H,a) = log p(S|H,a) + log p(T|S,H,a) + log p(Y_cont|S,T,H,a). 세 성분을 따로 계산해 성분별로 epoch를 고른다. FM이면 흐름 자리에 CFM 손실의 −½배를 둔다. _flow_log_density는 논문 식 3의 변수 변환 공식이다."),
    ("생성 순서: 상태 → 처치 → 생리값", "ventflow/models/profiti.py", ["ProFITi._sample_with_states"],
     "보고서 §4.2의 실패 원인이 이 순서에 있다. 24시간 상태 경로를 먼저 뽑고, 그 경로로 처치를, 마지막에 같은 시각의 처치를 조건으로 생리값을 생성한다. 그래서 처치를 지정해도 상태는 바뀌지 않고, 생리값은 처치를 '받은 환자'로 조건화된다(seeing)."),
    ("상태 모형의 생성과 첫 상태 제약", "ventflow/models/states.py", ["StateDecoder.sample"],
     "보고서 §2.3의 상태 제약 조건화. first_allowed로 첫 시각 분포를 결정의 허용 상태로 잘라 다시 정규화한 뒤 자기회귀로 이어 뽑아, p(Y|H, S₁∈A_a)에서 버리는 표본 없이 정확히 뽑는다."),
    ("처치 모형의 생성과 처치 지정", "ventflow/models/states.py", ["TreatDecoder.sample"],
     "처치(진정제 + 2·승압제, 4범주)를 시간별로 뽑는다. fixed를 주면 그 시각의 처치를 지정한 값으로 둔다(보고서 §4.2의 처치를 지정한 생성)."),
    ("조건부 Flow Matching", "ventflow/models/fm.py", ["VelocityField", "cfm_loss", "integrate"],
     "보고서 §2.2. 선형 경로 y_τ = (1−τ)z + τy의 목표 속도 y − z를 회귀로 배우고, 생성은 중점법으로 적분한다. h_null을 주면 classifier-free guidance로 v_∅ + w(v_c − v_∅)를 쓴다."),
    ("분류기 guidance", "ventflow/guidance/sampler.py", ["GuidedSampler.sample"],
     "보고서 §2.3의 분류기 guidance. 결정 없는 모델의 제안 표본 중 첫 시각 상태가 결정과 모순되는 것을 버리고(필터), 남은 표본을 분류기 확률로 재표집한다. 보고서 §4.3에서 개선은 대부분 이 필터에서 왔다."),
    ("상태 제약 조건화", "ventflow/guidance/sampler.py", ["ConstrainedSampler.sample"],
     "분류기 없이 첫 상태 제약만으로 정확히 조건화한다. 참 분류기가 1[S₁∈A_a]이므로 이론상 분류기 guidance와 같은 분포를 겨냥한다."),
    ("격자 생성과 실제 ABG 시각 판정", "ventflow/evaluate.py", ["grid_example", "actual_abg_hours", "score_grid_case"],
     "보고서 §3·§4.1. 실제 측정 시각 대신 1시간 격자 × 모든 변수로 생성해 측정 패턴의 미래 정보 누출을 막고, 같은 표본을 실제 ABG 시각에서만 판정한 결과를 따로 낸다(판정 기회 차이의 보정)."),
    ("처치를 지정한 생성(시나리오)", "ventflow/review/scenarios.py", ["generate", "summarize"],
     "보고서 §4.2·부록 D.3. 같은 seed로 처치만 바꿔 생성해 상태 경로와 기저 잡음을 공유하고(공통 난수), 사례별 '중단 − 유지' 차이와 95% 신뢰구간을 낸다."),
]


def _find(tree: ast.Module, dotted: str) -> ast.AST:
    parts = dotted.split(".")
    nodes = tree.body
    found = None
    for p in parts:
        found = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == p)
        nodes = found.body
    return found


def _source(path: Path, dotted: str) -> str:
    text = path.read_text(encoding="utf-8")
    node = _find(ast.parse(text), dotted)
    lines = text.splitlines()
    start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
    body = lines[start - 1 : node.end_lineno]
    indent = min(len(s) - len(s.lstrip()) for s in body if s.strip())
    return "\n".join(s[indent:] for s in body)


def main() -> None:
    out = ["# 부록 A. 핵심 코드 (각주 포함)", "",
           "저장소 소스에서 그대로 옮겼다(`python scripts/build_code_appendix.py`로 다시 만든다). 각 묶음 앞의 【주】는 보고서 본문과의 연결이고, 코드 안의 주석·docstring은 구현 의도다.", ""]
    for k, (title, rel, names, note) in enumerate(ITEMS, 1):
        path = ROOT / rel
        out += [f"## A.{k} {title}", "", f"【주 {k}】 {note}", "", f"파일: `{rel}`", ""]
        for name in names:
            out += [f"```python", _source(path, name), "```", ""]
    (ROOT / "docs" / "appendix_code.md").write_text("\n".join(out), encoding="utf-8")
    print(f"docs/appendix_code.md: {len(ITEMS)}개 묶음")


if __name__ == "__main__":
    main()
