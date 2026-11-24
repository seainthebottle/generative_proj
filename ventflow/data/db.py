"""PostgreSQL 연결(project_plan.md 2.1). 모든 세션은 읽기 전용으로 연다."""

from __future__ import annotations

from contextlib import contextmanager

import psycopg

from ventflow.config.settings import DBSettings, load_db_settings


@contextmanager
def connect(settings: DBSettings | None = None):
    settings = settings or load_db_settings()
    with psycopg.connect(**settings.conninfo(), connect_timeout=10) as conn:
        conn.read_only = True
        yield conn
