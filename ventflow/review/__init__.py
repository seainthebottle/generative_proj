"""연구자용 사례 검토 화면(review.html, project_plan.md 6장).

- forecaster.py: 모델과 무관한 생성 인터페이스(Forecaster)와 모델별 어댑터 등록.
- context.py: 실제 자료 적재, 사례별 표시용 자료(이력·실제 관측·시간별 상태).
- export.py: 사례 선택 → 모델별·조건별 격자 생성 → 요약 → review.html.

화면은 환자 단위 자료를 담으므로 로컬에서만 연다(2.5).
"""
