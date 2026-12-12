"""Versioned schema migrations.

The initial schema is created by SQLAlchemy ``create_all``. Later schema changes are
appended here as (version, description, fn(connection)). Each runs once, in order, and the
applied version is stored in system_state['schema_version'].

PostgreSQL path: set DATABASE_URL=postgresql+psycopg://user:pass@host/db and install
``psycopg[binary]``. All models use portable column types (JSON, DateTime, Float), so the
same migrations apply. For larger teams, Alembic can be adopted by running
``alembic init`` and ``alembic revision --autogenerate`` against database.models.Base.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

from sqlalchemy.engine import Connection


def _m1_initial(conn: Connection) -> None:
    # Tables are created by Base.metadata.create_all; this marks the baseline.
    return None


MIGRATIONS: List[Tuple[int, str, Callable[[Connection], None]]] = [
    (1, "initial schema baseline", _m1_initial),
]
