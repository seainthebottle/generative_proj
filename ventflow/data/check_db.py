"""DB 접속과 필요한 테이블을 점검한다.

    python -m ventflow.data.check_db

환자 단위 행은 읽지 않는다(2.5). 출력은 스키마·테이블 존재 여부와 pg_class의 행 수 추정치뿐이다.
"""

from __future__ import annotations

import sys

from ventflow.config.settings import load_db_settings
from ventflow.data.db import connect

# (스키마 키, 테이블, 필수 여부)
REQUIRED = [
    ("hosp", "patients", True),
    ("hosp", "admissions", True),
    ("icu", "icustays", True),
    ("icu", "chartevents", True),
    ("icu", "inputevents", True),
    ("icu", "outputevents", True),
    ("icu", "procedureevents", True),
    ("icu", "d_items", True),
    ("hosp", "labevents", True),
    ("derived", "ventilation", False),
    ("derived", "oxygen_delivery", False),
    ("derived", "vasoactive_agent", False),
]


def main() -> int:
    try:
        s = load_db_settings()
    except RuntimeError as e:
        print(f"[실패] {e}")
        return 1
    schemas = {"hosp": s.schema_hosp, "icu": s.schema_icu, "derived": s.schema_derived}
    print(f"접속 대상: {s.describe()}  (MIMIC_VERSION={s.mimic_version})")

    try:
        with connect(s) as conn:
            version = conn.execute("show server_version").fetchone()[0]
            print(f"[성공] PostgreSQL {version}, 읽기 전용 세션\n")
            ok = True
            for key, table, required in REQUIRED:
                schema = schemas[key]
                row = conn.execute(
                    """
                    select c.reltuples::bigint
                    from pg_class c join pg_namespace n on n.oid = c.relnamespace
                    where n.nspname = %s and c.relname = %s and c.relkind in ('r', 'm', 'v', 'p')
                    """,
                    (schema, table),
                ).fetchone()
                name = f"{schema}.{table}"
                if row is None:
                    mark = "없음 (필수)" if required else "없음 (mimic-code 파생, 나중에 필요)"
                    ok &= not required
                    print(f"  {'✗' if required else '△'} {name:40s} {mark}")
                else:
                    est = f"약 {row[0]:,}행" if row[0] >= 0 else "통계 없음(ANALYZE 전)"
                    print(f"  ✓ {name:40s} {est}")
    except Exception as e:  # 접속 오류 메시지에는 비밀번호가 포함되지 않는다
        print(f"[실패] 접속 오류: {type(e).__name__}: {e}")
        return 1

    print("\n필수 테이블 모두 있음" if ok else "\n필수 테이블이 빠졌습니다. 스키마 이름(.env)을 확인하세요.")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
