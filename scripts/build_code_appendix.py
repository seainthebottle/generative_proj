"""보고서 부록 C(각주를 단 핵심 코드)를 소스에서 뽑아 docs/appendix_code.md로 만든다.

코드는 저장소의 현재 소스를 그대로 옮기고(ast로 함수·클래스 범위를 찾음), 각 묶음 앞에 보고서 본문과 이어 주는
각주를 단다. 코드 안의 주석·docstring도 구현 의도를 설명하는 각주 역할을 한다.

    python scripts/build_code_appendix.py
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (제목, 파일, [이름 또는 "Class.method", 다른 파일이면 "경로::이름"], 각주)
ITEMS = [
    ("Element-wise conditional affine 변환(EL)", "ventflow/models/nf.py", ["ConditionalAffine"],
     "보고서 부록 A.3.3의 EL. Query마다 조건 embedding h로부터 scale과 shift를 만들어 값 y를 변환한다. Log scale을 tanh로 ±3 안에 묶어 inverse가 수치적으로 안정되게 했다."),
    ("SITA와 row diagonal dominance", "ventflow/models/nf.py", ["SITA"],
     "보고서 부록 A.3.3의 SITA. Lower-triangular 행렬이므로 determinant는 대각 원소의 곱이고, inverse는 전진 대입으로 구한다. 이 연구는 각 행의 off-diagonal 절댓값 합을 대각 원소의 ρ = 0.9배 미만으로 묶어(row diagonal dominance), 학습 때보다 긴 grid query 목록을 생성할 때도 inverse가 발산하지 않게 했다(보고서 부록 A.3 표)."),
    ("Shiesh activation", "ventflow/models/nf.py", ["_shiesh_core", "_shiesh_log_derivative", "Shiesh"],
     "보고서 부록 A.3.3의 Shiesh. ODE ∂v/∂τ = tanh(b·v)의 해로 만든, invertible하고 실수 전체를 덮는 activation이다. Inverse와 log 미분이 닫힌 형태여서 exact log-likelihood 계산에 그대로 들어간다."),
    ("Conditional triangular flow(profiti-block을 쌓은 f⁻¹)", "ventflow/models/nf.py", ["ConditionalTriangularFlow"],
     "보고서 부록 A.3.3의 profiti-block. EL → SITA → Shiesh block을 쌓고 끝에 EL을 하나 더 둔다. forward는 데이터 y를 base noise z로 보내며 z와 log-determinant를 돌려주고, inverse는 z에서 y를 만드는 생성 방향이다."),
    ("Log-likelihood의 분해와 NF의 exact density", "ventflow/models/model.py",
     ["ForecastModel.log_prob_parts", "ventflow/models/nf.py::ProFITiFlow.log_density"],
     "보고서 2장과 부록 A.2의 분해 log p(Y|H,a) = log p(S|H,a) + log p(T|S,H,a) + log p(Y_cont|S,T,H,a)를 구현한다. 세 성분(state 경로, treatment 경로, 연속 임상 변수)의 log-likelihood를 따로 계산하므로 epoch도 성분별로 고른다. 연속 임상 변수 generator가 FM이면 그 성분의 log-likelihood 자리에 CFM loss의 −½배를 넣는다. ProFITiFlow.log_density는 보고서 부록 A.3.2 식 3의 change-of-variables 공식이다."),
    ("Generative order: state → treatment → 연속 임상 변수", "ventflow/models/model.py", ["ForecastModel._sample_with_states"],
     "보고서 3장과 부록 B.4에서 treatment 지정 생성이 실패한 원인이 이 순서에 있다. 모델은 24시간 respiratory support state 경로를 먼저 뽑고, 그 경로를 조건으로 treatment 경로를 뽑은 뒤, 마지막으로 같은 시각의 treatment를 조건으로 연속 임상 변수를 생성한다. 그래서 treatment를 지정해도 state 경로는 바뀌지 않고, 연속 임상 변수는 그 treatment를 받은 환자 집단으로 conditioning될 뿐이다(intervention이 아니다)."),
    ("State model의 생성과 첫 state 제약", "ventflow/models/states.py", ["StateDecoder.sample"],
     "보고서 2장의 state-constrained conditioning. first_allowed로 첫 시각 state 분포를 결정 a와 양립하는 state 집합 S_a로 잘라 다시 정규화한 뒤, 이후 시각은 autoregressive하게 이어 뽑는다. 그 결과 p(Y | H, S₁ ∈ S_a)에서 버리는 표본 없이 정확히 뽑는다."),
    ("Treatment model의 생성과 treatment 지정", "ventflow/models/states.py", ["TreatDecoder.sample"],
     "시간별 treatment를 4개 범주(sedative 지속 주입 여부 + 2 × vasopressor 사용 여부로 부호화)로 뽑는다. fixed를 주면 그 시각의 treatment를 지정한 값으로 고정한다(보고서 부록 B.3의 treatment 지정 생성)."),
    ("Conditional Flow Matching과 classifier-free guidance", "ventflow/models/fm.py", ["VelocityField", "cfm_loss", "integrate", "FMGenerator.loss", "FMGenerator.decode"],
     "보고서 2장과 부록 A.4의 FM. Noise z와 데이터 y를 잇는 직선 경로 y_τ = (1−τ)z + τy 위에서 목표 속도 y − z를 regression으로 배우고, 생성할 때는 midpoint method로 적분한다. 조건을 모두 가린 embedding h_null을 주면 classifier-free guidance로 v_∅ + w(v_c − v_∅)를 쓴다(v_c: 조건부 velocity, v_∅: 조건 없는 velocity). FMGenerator는 base noise 변환과 중심 μ의 빼기·더하기를 학습(loss)과 생성(decode)에 같이 적용한다."),
    ("Classifier guidance", "ventflow/guidance/sampler.py", ["GuidedSampler.sample"],
     "보고서 2장의 classifier guidance. 결정 없이 학습한 모델에서 뽑은 proposal 표본 중 첫 시각 state가 결정 a와 모순되는 표본을 버리고(filter), 남은 표본을 classifier 확률로 importance resampling한다. 보고서 부록 B.4에서 classifier guidance가 보인 개선은 대부분 이 filter에서 왔다."),
    ("State-constrained conditioning", "ventflow/guidance/sampler.py", ["ConstrainedSampler.sample"],
     "Classifier 없이 첫 state 제약(C.7)만으로 정확히 conditioning한다. 이론적으로 올바른 classifier는 indicator 1[S₁ ∈ S_a]이므로, classifier guidance(C.10)와 같은 분포를 겨냥한다."),
    ("Grid 생성과 실제 ABG 시각 판정", "ventflow/evaluate.py", ["grid_example", "actual_abg_hours", "score_grid_case"],
     "보고서 부록 A.2와 B.2. 실제 측정 시각 대신 1시간 grid × 모든 변수를 query로 생성해, 측정 패턴을 통한 미래 정보 누출을 막는다. 또한 같은 생성 표본으로 ABG 기준 event를 그 사례에서 실제로 ABG를 잰 시각에서만 다시 판정해, 관측과 판정 기회(측정 여부와 횟수)를 맞춘 결과를 따로 낸다."),
    ("Treatment를 지정한 생성(시나리오)", "ventflow/review/scenarios.py", ["generate", "summarize"],
     "보고서 부록 B.4와 B.4.1. 같은 seed로 treatment만 바꿔 생성해 시나리오끼리 state 경로와 base noise를 공유하게 하고(common random numbers), 사례별로 treatment 중단 시나리오와 유지 시나리오의 생성값 평균 차이('중단 − 유지')와 95% CI를 낸다."),
    ("FM의 query별 중심과 잔차 mixing", "ventflow/models/fm.py", ["MixVelocityField"],
     "보고서 2장과 부록 A.4. 분포의 중심은 query 자신의 값과 조건만 보는 pointwise 네트워크 g가 정하고, query 사이의 상관은 평균 head m으로 중심을 뺀 잔차에 거는 유계 선형 mixing이 맡는다. 측정 패턴은 mixing 계수에만 들어가고 평균이 0인 잔차에 곱해지므로 분포의 중심을 옮기지 못한다(부록 A.4.1). 출력 head는 0으로 초기화해 학습 시작 때 생성이 항등이다."),
    ("GP base noise와 모수 추정", "ventflow/models/fm.py", ["gp_covariance", "coregionalization_mix", "correlated_noise"],
     "보고서 부록 A.4·B.2.1과 부록 A.4.3. 변수마다 시간 커널 K_w = ρ_w + (1 − ρ_w)·exp(−|Δt|/ℓ_w)의 독립 GP를 같은 시각 변수 간 상관 행렬 R의 대칭 제곱근 M = R^½로 섞은 공분산 Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)(linear model of coregionalization)의 Cholesky 인수로 독립 noise를 변환한다. 공분산은 query의 시각·변수로만 정해져 학습(cfm_loss)과 생성(integrate 앞)에서 같은 함수를 쓴다. ρ_v·ℓ_v는 학습 전에 직전 모델의 평균 head 잔차에서 같은 변수 짝의 상관을 시간 차이별로 모아 맞춘다(아래 fit_curve)."),
    ("GP base noise 모수의 맞춤", "ventflow/fit_fm_noise.py", ["pair_table", "fit_curve", "cross_pair_table", "fit_cross"],
     "C.15의 ρ_w·ℓ_w와 변수 간 상관 행렬 R을 정하는 함수. 잔차를 변수별로 표준화한 뒤 같은 사례·같은 변수 query 짝의 상관을 시간 차이 구간별로 모으고, 짝 수 가중 최소제곱 격자 탐색으로 곡선을 맞춘다. R은 같은 사례에서 0.5시간 안에 잰 서로 다른 변수 짝의 잔차 상관으로 만들고 대각 1인 양의 정부호로 고친다(보고서 부록 A.4)."),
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
    out = ["# 부록 C. 핵심 코드 (각주 포함)", "",
           "저장소 소스에서 그대로 옮겼다(`python scripts/build_code_appendix.py`로 다시 만든다). 각 묶음 앞의 【주】는 보고서 본문과의 연결이고, 코드 안의 주석·docstring은 구현 의도다.", ""]
    for k, (title, rel, names, note) in enumerate(ITEMS, 1):
        refs = [tuple(n.split("::")) if "::" in n else (rel, n) for n in names]
        files = list(dict.fromkeys(r for r, _ in refs))
        out += [f"## C.{k} {title}", "", f"【주 {k}】 {note}", "", "파일: " + ", ".join(f"`{r}`" for r in files), ""]
        for r, name in refs:
            out += [f"```python", _source(ROOT / r, name), "```", ""]
    (ROOT / "docs" / "appendix_code.md").write_text("\n".join(out), encoding="utf-8")
    print(f"docs/appendix_code.md: {len(ITEMS)}개 묶음")


if __name__ == "__main__":
    main()
