import logging

from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import DATABASE_URL

logger = logging.getLogger(__name__)

DEFAULT_SQLITE_URL = "sqlite:///./rag_fallback.db"


def _configure_sqlite_pragmas(dbapi_connection, _connection_record):
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA busy_timeout=30000;")
    finally:
        cursor.close()


def _build_engine(db_url: str):
    is_sqlite = db_url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
    eng = create_engine(db_url, connect_args=connect_args)
    if is_sqlite:
        event.listen(eng, "connect", _configure_sqlite_pragmas)
    return eng


_configured_url = (DATABASE_URL or "").strip() or DEFAULT_SQLITE_URL

try:
    engine = _build_engine(_configured_url)
    with engine.connect():
        pass
except Exception:
    logger.warning("Failed to connect to configured database. Falling back to local SQLite.")
    engine = _build_engine(DEFAULT_SQLITE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
