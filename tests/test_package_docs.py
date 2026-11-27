"""ventflow/README.md가 패키지의 실제 파일 구성과 맞는지 점검한다.

- ventflow/ 아래의 모든 .py 파일은 README에 패키지 기준 경로(예: `data/cohort.py`)로 적혀 있어야 한다.
- README에 링크로 적힌 패키지 안 경로는 실제로 있어야 한다.

파일을 추가·삭제·이동했는데 README를 고치지 않으면 이 테스트가 실패한다.
"""

import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "ventflow"
DOC = PKG / "README.md"


def _package_files() -> set[str]:
    return {
        p.relative_to(PKG).as_posix()
        for p in PKG.rglob("*.py")
        if "__pycache__" not in p.parts
    }


def _linked_paths(text: str) -> set[str]:
    """README의 markdown 링크 대상 중 패키지 안을 가리키는 것(../로 시작하지 않는 상대 경로)."""
    targets = re.findall(r"\]\(([^)#\s]+)\)", text)
    return {t.rstrip("/") for t in targets if not t.startswith(("../", "http://", "https://"))}


def test_every_module_is_documented():
    text = DOC.read_text(encoding="utf-8")
    linked = _linked_paths(text)
    missing = sorted(f for f in _package_files() if f not in linked)
    assert not missing, f"ventflow/README.md에 설명이 없는 파일: {missing}"


def test_documented_paths_exist():
    text = DOC.read_text(encoding="utf-8")
    stale = sorted(t for t in _linked_paths(text) if not (PKG / t).exists())
    assert not stale, f"ventflow/README.md에 적혔지만 없는 경로: {stale}"
