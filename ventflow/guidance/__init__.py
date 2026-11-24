"""2단계: classifier guidance를 통한 전략별 예측(project_plan.md 5.2의 2단계, 7장 guidance 점검).

- grid.py: 분류기 입력 격자(hr·map·rr·spo2의 1시간 격자)와 생성 시 필요한 질의 추가.
- classifier.py: 전략 분류기 p_φ(a | H, Y). 기반 모델의 이력 인코더는 고정해 그대로 쓴다.
- sampler.py: importance resampling + 정합성 필터 + 사례별 진단(ESS, positivity, 버린 비율).
- train_classifier.py: 분류기 학습, temperature scaling, 측정 패턴 누출 점검.
"""
