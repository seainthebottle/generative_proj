"""`.env` 설정 읽기(project_plan.md 2.1).

접속 정보는 환경 변수 또는 프로젝트 루트의 `.env`에서 읽는다. 비밀번호는 출력하거나 기록하지 않는다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

def _resolve_project_root() -> Path:
    here = Path(__file__).resolve().parents[2]
    if (here / "data").exists():
        return here
    for anc in here.parents:
        if (anc / "data").exists() and (anc / "outputs").exists():
            return anc
    return here


PROJECT_ROOT = _resolve_project_root()


@dataclass(frozen=True)
class DBSettings:
    host: str
    port: int
    dbname: str
    user: str
    password: str
    schema_hosp: str
    schema_icu: str
    schema_derived: str
    mimic_version: str

    def conninfo(self) -> dict:
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
        }

    def describe(self) -> str:
        """비밀번호를 뺀 접속 요약."""
        return f"{self.user or '(user 없음)'}@{self.host}:{self.port}/{self.dbname}"


def load_db_settings(env_file: str | Path | None = None) -> DBSettings:
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    missing = [k for k in ("PGHOST", "PGDATABASE", "PGUSER") if not os.getenv(k)]
    if missing:
        raise RuntimeError(f".env에 값이 없습니다: {', '.join(missing)}")
    return DBSettings(
        host=os.environ["PGHOST"],
        port=int(os.getenv("PGPORT", "5432")),
        dbname=os.environ["PGDATABASE"],
        user=os.environ["PGUSER"],
        password=os.getenv("PGPASSWORD", ""),
        schema_hosp=os.getenv("MIMIC_SCHEMA_HOSP", "mimiciv_hosp"),
        schema_icu=os.getenv("MIMIC_SCHEMA_ICU", "mimiciv_icu"),
        schema_derived=os.getenv("MIMIC_SCHEMA_DERIVED", "mimiciv_derived"),
        mimic_version=os.getenv("MIMIC_VERSION", "3.1"),
    )
