"""보고서 부록 C(각주를 단 핵심 코드)를 소스에서 뽑아 docs/appendix_code.md로 만든다.

코드는 저장소의 현재 소스를 그대로 옮기고(ast로 함수·클래스 범위를 찾음), 주요 구성 요소별로 묶어 각 묶음과
항목 앞에 보고서 본문과 이어 주는 각주를 단다. 코드 안의 주석·docstring도 구현 의도를 설명하는 각주 역할을 한다.
전체 코드가 아니라 핵심만 싣는다. 빠진 부분은 각 묶음의 각주에서 파일 위치를 알려 준다.

    python scripts/build_code_appendix.py
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (묶음 제목, 묶음 각주, [(항목 제목, 파일, [이름 또는 "Class.method", 다른 파일이면 "경로::이름"], 항목 각주)])
GROUPS = [
    ("전체 모델 구성: 학습 목적의 분해와 생성 순서",
     "보고서 2장과 부록 A.2. NF와 FM은 이 골격(ForecastModel)을 함께 쓰고 연속 임상 변수 generator만 다르다(C.2, C.3).",
     [
         ("Log-likelihood의 분해", "ventflow/models/model.py", ["ForecastModel.log_prob_parts"],
          "log p(Y|H,a) = log p(S|H,a) + log p(T|S,H,a) + log p(Y_cont|S,T,H,a)를 구현한다. 세 성분(state 경로, treatment 경로, 연속 임상 변수)의 log-likelihood를 따로 계산하므로 epoch도 성분별로 고른다. 연속 임상 변수 generator가 FM이면 그 자리에 CFM loss의 -1/2배를 넣는다(C.3.1)."),
         ("Generative order: state → treatment → 연속 임상 변수", "ventflow/models/model.py", ["ForecastModel._sample_with_states"],
          "보고서 3장과 부록 B.4에서 treatment 지정 생성이 실패한 원인이 이 순서에 있다. 24시간 state 경로를 먼저 뽑고, 그 경로를 조건으로 treatment 경로를 뽑은 뒤, 마지막으로 같은 시각의 treatment를 조건으로 연속 임상 변수를 생성한다. 그래서 treatment를 지정해도 state 경로는 바뀌지 않고, 연속 임상 변수는 그 treatment를 받은 환자 집단으로 conditioning될 뿐이다(intervention이 아니다)."),
     ]),
    ("Conditional normalizing flow(ProFITi, NF)",
     "보고서 부록 A.3. 목표 1·2의 비교 기준인 NF의 구성 요소다. profiti-block은 EL → SITA → Shiesh 순서이고(C.2.4), 전체 변환의 log-determinant가 식 3의 exact density를 준다(C.2.5).",
     [
         ("Element-wise conditional affine(EL)", "ventflow/models/nf.py", ["ConditionalAffine"],
          "Query마다 조건 embedding h로부터 scale과 shift를 만들어 값을 변환한다. Log scale을 tanh로 ±3 안에 묶어 inverse가 수치적으로 안정되게 했다."),
         ("SITA와 row diagonal dominance", "ventflow/models/nf.py", ["SITA"],
          "Lower-triangular 행렬이므로 determinant는 대각 원소의 곱이고, inverse는 전진 대입으로 구한다. 각 행의 off-diagonal 절댓값 합을 대각 원소의 ρ = 0.9배 미만으로 묶어(row diagonal dominance), 학습 때보다 긴 grid query 목록을 생성할 때도 inverse가 발산하지 않게 했다(부록 A.3 표)."),
         ("Shiesh activation", "ventflow/models/nf.py", ["Shiesh"],
          "ODE ∂v/∂τ = tanh(b·v)의 해로 만든, invertible하고 실수 전체를 덮는 activation이다. Inverse와 log 미분이 닫힌 형태여서(같은 파일의 _shiesh_core, _shiesh_log_derivative) exact log-likelihood 계산에 그대로 들어간다."),
         ("Conditional triangular flow(profiti-block을 쌓은 f⁻¹)", "ventflow/models/nf.py", ["ConditionalTriangularFlow"],
          "EL → SITA → Shiesh block을 쌓고 끝에 EL을 하나 더 둔다. forward는 데이터 y를 잠재 변수 z로 보내며 z와 log-determinant를 돌려주고, inverse는 z에서 y를 만드는 생성 방향이다."),
         ("Exact density(식 3)", "ventflow/models/nf.py", ["ProFITiFlow.log_density"],
          "보고서 부록 A.3.2 식 3의 change-of-variables 공식이다."),
     ]),
    ("Conditional Flow Matching(FM)",
     "보고서 부록 A.4. 코드의 기호와 식 번호는 Lipman et al.(2024, Flow Matching Guide and Code)을 따른다(x_0 = X_0, x_1 = X_1, x_t = X_τ, u = u^θ_τ, h = 조건 embedding). 학습(C.3.1)과 생성(C.3.2)이 FM의 전부이고, 나머지는 이 문제에 맞춘 velocity field 구조(C.3.3)와 원천 분포(C.3.4)다. 처음 쓴 attention velocity field(VelocityField), GP 원천에서 X_0를 뽑는 correlated_noise는 ventflow/models/fm.py에, GP 모수를 잔차 상관으로 맞추는 코드는 ventflow/fit_fm_noise.py에 있다.",
     [
         ("학습: CFM loss", "ventflow/models/fm.py", ["cfm_loss", "FMGenerator.loss"],
          "직선 경로 X_τ = τ·X_1 + (1−τ)·X_0 위에서 목표 속도 X_1 − X_0를 regression으로 배운다(같은 책 식 2.9·4.86). FMGenerator.loss는 마지막 관측값 μ를 빼고(부록 A.4.2) 원천 분포 변환을 넘긴다."),
         ("생성: flow ODE 적분과 classifier-free guidance", "ventflow/models/fm.py", ["integrate", "FMGenerator.decode"],
          "Flow ODE(식 3.19)를 midpoint method로 적분한다(§3.4.2). 조건을 모두 가린 embedding h_null을 주면 classifier-free guidance로 (1 − w)·u^θ(·|∅) + w·u^θ(·|c)를 쓴다(식 4.93). FMGenerator.decode는 원천 X_0를 뽑아 적분한 뒤 μ를 더한다."),
         ("Query별 중심과 잔차 mixing", "ventflow/models/fm.py", ["MixVelocityField"],
          "분포의 중심은 query 자신의 값과 조건만 보는 pointwise 네트워크 g가 정하고, query 사이의 상관은 평균 head m으로 중심을 뺀 잔차 X_τ,j − τ·m(h_j)에 거는 유계 선형 mixing이 맡는다. 측정 패턴은 mixing 계수에만 들어가고 평균이 0인 잔차에 곱해지므로 분포의 중심을 옮기지 못한다(부록 A.4.1)."),
         ("Gaussian process 원천 분포", "ventflow/models/fm.py", ["gp_covariance", "coregionalization_mix"],
          "변수마다 시간 커널 K_w = ρ_w + (1 − ρ_w)·exp(−|Δt|/ℓ_w)의 독립 GP를 같은 시각 변수 간 상관 행렬 R의 대칭 제곱근 M = R^(1/2)로 섞은 공분산 Σ = Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)(linear model of coregionalization)를 만든다(부록 A.4.3). 원천 X_0 ~ N(0, Σ)는 이 Σ의 Cholesky 인수로 뽑는다. 공분산은 query의 시각·변수로만 정해져 X_1과 독립이다."),
     ]),
    ("결정 conditioning과 g-computation",
     "보고서 2장, 부록 A.5–A.7, B.3–B.4. 네 conditioning 방법 중 classifier guidance(ventflow/guidance/sampler.py의 GuidedSampler)는 같은 분포를 겨냥하므로 여기서는 state-constrained conditioning만 싣는다. Treatment model의 지정(ventflow/models/states.py의 TreatDecoder.sample)과 시나리오 요약(ventflow/review/scenarios.py의 summarize)도 같은 파일에 있다.",
     [
         ("첫 state 제약", "ventflow/models/states.py", ["StateDecoder.sample"],
          "first_allowed로 첫 시각 state 분포를 결정 a와 양립하는 state 집합 S_a로 잘라 다시 정규화한 뒤, 이후 시각은 autoregressive하게 이어 뽑는다. 그 결과 p(Y | H, S₁ ∈ S_a)에서 버리는 표본 없이 정확히 뽑는다."),
         ("State-constrained conditioning", "ventflow/guidance/sampler.py", ["ConstrainedSampler.sample"],
          "Classifier 없이 첫 state 제약만으로 정확히 conditioning한다. 이론적으로 올바른 classifier는 indicator 1[S₁ ∈ S_a]이므로 classifier guidance와 같은 분포를 겨냥한다."),
         ("Treatment를 지정한 생성(시나리오)", "ventflow/review/scenarios.py", ["generate"],
          "같은 seed로 treatment만 바꿔 생성해 시나리오끼리 state 경로와 base noise를 공유하게 한다(common random numbers). 사례별 '중단 − 유지' 차이는 이 표본들로 계산한다(부록 B.4.1)."),
     ]),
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
    # 정의 바로 위에 붙은 주석(변경 이유 등)도 함께 옮긴다. "# -----" 구분선은 뺀다.
    while start > 1 and lines[start - 2].lstrip().startswith("#") and not lines[start - 2].lstrip().startswith("# ---"):
        start -= 1
    body = lines[start - 1 : node.end_lineno]
    indent = min(len(s) - len(s.lstrip()) for s in body if s.strip())
    return "\n".join(s[indent:] for s in body)


def main() -> None:
    out = ["# 부록 C. 핵심 코드 (각주 포함)", "",
           "저장소 소스에서 핵심만 그대로 옮겼다(`python scripts/build_code_appendix.py`로 다시 만든다). 주요 구성 요소별로 묶었고, 묶음과 항목 앞의 【주】는 보고서 본문과의 연결, 코드 안의 주석·docstring은 구현 의도다. 전체 코드는 저장소에 있다.", ""]
    for g, (gtitle, gnote, items) in enumerate(GROUPS, 1):
        out += [f"## C.{g} {gtitle}", "", f"【주 C.{g}】 {gnote}", ""]
        for i, (title, rel, names, note) in enumerate(items, 1):
            refs = [tuple(n.split("::")) if "::" in n else (rel, n) for n in names]
            files = list(dict.fromkeys(r for r, _ in refs))
            out += [f"### C.{g}.{i} {title}", "", f"【주 C.{g}.{i}】 {note}", "",
                    "파일: " + ", ".join(f"`{r}`" for r in files), ""]
            for r, name in refs:
                out += ["```python", _source(ROOT / r, name), "```", ""]
    (ROOT / "docs" / "appendix_code.md").write_text("\n".join(out), encoding="utf-8")
    n = sum(len(items) for _, _, items in GROUPS)
    print(f"docs/appendix_code.md: {len(GROUPS)}개 묶음, {n}개 항목")


if __name__ == "__main__":
    main()
