"""Database access layer: engine/session management, migrations, backups, health checks."""
from __future__ import annotations

import logging
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy import create_engine, event, select, text
from sqlalchemy.orm import Session, sessionmaker

from database.migrations import MIGRATIONS
from database.models import Base, SystemState, utcnow

log = logging.getLogger(__name__)


class Database:
    def __init__(self, url: str):
        self.url = url
        self.is_sqlite = url.startswith("sqlite")
        kwargs: dict = {"future": True, "pool_pre_ping": True}
        if self.is_sqlite:
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        self.engine = create_engine(url, **kwargs)
        if self.is_sqlite:
            @event.listens_for(self.engine, "connect")
            def _pragmas(dbapi_conn, _):  # noqa: ANN001
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")      # dashboard reads while engine writes
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()
        self._Session = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ sessions
    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self._Session()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    # ------------------------------------------------------------------ schema
    def init(self) -> None:
        Base.metadata.create_all(self.engine)
        self._migrate()

    def _migrate(self) -> None:
        current = int((self.get_state("schema_version") or {}).get("version", 0))
        for version, description, fn in MIGRATIONS:
            if version > current:
                log.info("applying migration %s: %s", version, description)
                with self.engine.begin() as conn:
                    fn(conn)
                self.set_state("schema_version", {"version": version, "applied": utcnow().isoformat()})

    # ------------------------------------------------------------------ kv state
    def get_state(self, key: str) -> Optional[dict]:
        with self.session() as s:
            row = s.get(SystemState, key)
            return dict(row.value) if row else None

    def set_state(self, key: str, value: dict) -> None:
        with self._lock, self.session() as s:
            row = s.get(SystemState, key)
            if row:
                row.value = value
                row.updated_at = utcnow()
            else:
                s.add(SystemState(key=key, value=value))

    # ------------------------------------------------------------------ ops
    def health_check(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:  # pragma: no cover - exercised via supervisor tests
            log.error("database health check failed: %s", exc)
            return False

    def backup(self, backup_dir: Path, keep: int = 14) -> Optional[Path]:
        """Online SQLite backup (consistent while the engine is writing). PostgreSQL: use pg_dump."""
        if not self.is_sqlite:
            log.info("backup skipped: non-SQLite database, use pg_dump")
            return None
        src = self.url.replace("sqlite:///", "")
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest = backup_dir / f"{Path(src).stem}_{datetime.now():%Y%m%d_%H%M%S}.db"
        with sqlite3.connect(src) as source, sqlite3.connect(dest) as target:
            source.backup(target)
        backups = sorted(backup_dir.glob(f"{Path(src).stem}_*.db"))
        for old in backups[:-keep]:
            old.unlink(missing_ok=True)
        log.info("database backup written: %s", dest.name)
        return dest


_db: Optional[Database] = None


def get_database(url: Optional[str] = None) -> Database:
    global _db
    if _db is None or (url and url != _db.url):
        if url is None:
            from config.settings import default_database_url, get_secrets
            sec = get_secrets()
            url = sec.database_url or default_database_url(sec.engine_mode)
        _db = Database(url)
        _db.init()
    return _db


def latest(session: Session, model: Any, order_col: Any, n: int = 1):
    return session.execute(select(model).order_by(order_col.desc()).limit(n)).scalars().all()


__all__ = ["Database", "get_database", "latest", "shutil"]
