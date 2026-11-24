"""M1에 필요한 PostgreSQL 조회(project_plan.md 2.2, 2.3).

조회 결과는 환자 단위 자료이므로 `data/` 아래 중간 파일로만 저장하고 화면에 출력하지 않는다(2.5).
"""

from __future__ import annotations

import pandas as pd

from ventflow.config.settings import DBSettings

# procedureevents 항목(2.2, 2.3)
ITEM_EXTUBATION = 227194
ITEM_UNPLANNED_EXTUBATION = (225468, 225477)
ITEM_TRACHEOSTOMY = (225448, 226237)
ITEM_INTUBATION = 224385
# chartevents 코드 상태 항목(2.2)
ITEM_CODE_STATUS = (223758, 228687, 229784)


def _frame(conn, sql: str, params=None) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    cols = [d.name for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def fetch_stays(conn, s: DBSettings) -> pd.DataFrame:
    """모든 ICU 입실과 환자·입원 정보. 입실 순서(rn)는 subject_id별 입실 시각으로 직접 계산한다."""
    return _frame(
        conn,
        f"""
        with s as (
            select i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime, i.first_careunit,
                   row_number() over (partition by i.subject_id order by i.intime, i.stay_id) as stay_seq
            from {s.schema_icu}.icustays i
        )
        select s.*, p.gender,
               p.anchor_age + extract(year from s.intime)::int - p.anchor_year as age,
               a.admission_type, a.deathtime, p.dod
        from s
        join {s.schema_hosp}.patients p using (subject_id)
        join {s.schema_hosp}.admissions a using (subject_id, hadm_id)
        """,
    )


def fetch_ventilation(conn, s: DBSettings) -> pd.DataFrame:
    return _frame(
        conn,
        f"select stay_id, starttime, endtime, ventilation_status from {s.schema_derived}.ventilation",
    )


def fetch_airway_procedures(conn, s: DBSettings) -> pd.DataFrame:
    items = (ITEM_EXTUBATION, ITEM_INTUBATION, *ITEM_UNPLANNED_EXTUBATION, *ITEM_TRACHEOSTOMY)
    return _frame(
        conn,
        f"""
        select stay_id, itemid, starttime, storetime
        from {s.schema_icu}.procedureevents
        where itemid = any(%s) and coalesce(statusdescription, '') <> 'Rewritten'
        """,
        (list(items),),
    )


def fetch_code_status(conn, s: DBSettings) -> pd.DataFrame:
    """ICU 기록과 병원 POE 처방의 코드 상태. available_time은 저장 시각(ICU) 또는 처방 시각(POE)."""
    chart = _frame(
        conn,
        f"""
        select hadm_id, coalesce(storetime, charttime) as available_time, value, 'chart' as source
        from {s.schema_icu}.chartevents
        where itemid = any(%s) and value is not null
        """,
        (list(ITEM_CODE_STATUS),),
    )
    poe = _frame(
        conn,
        f"""
        select p.hadm_id, p.ordertime as available_time, d.field_value as value, 'poe' as source
        from {s.schema_hosp}.poe p
        join {s.schema_hosp}.poe_detail d using (poe_id)
        where d.field_name = 'Code status' and p.transaction_type <> 'D/C'
        """,
    )
    return pd.concat([chart, poe], ignore_index=True)
