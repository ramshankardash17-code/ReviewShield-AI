"""SQLAlchemy engine and session management optimized for Neon PostgreSQL and local SQLite."""

from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM entities."""
    pass


def _normalize_db_url(raw_url: str) -> str:
    """Ensure PostgreSQL URLs use psycopg v3 driver and SSL when targeting Neon."""
    if raw_url.startswith("postgres://"):
        raw_url = raw_url.replace("postgres://", "postgresql+psycopg://", 1)
    elif raw_url.startswith("postgresql://") and "+psycopg" not in raw_url:
        raw_url = raw_url.replace("postgresql://", "postgresql+psycopg://", 1)
    return raw_url


def _build_engine():
    settings = get_settings()
    db_url = _normalize_db_url(settings.DATABASE_URL)

    if db_url.startswith("sqlite"):
        db_path = db_url.replace("sqlite:///", "", 1)
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        eng = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
            future=True,
        )

        @event.listens_for(eng, "connect")
        def _enable_sqlite_fk(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return eng

    # PostgreSQL / Neon serverless pooling configuration
    connect_args = {}
    if "neon.tech" in db_url and "sslmode" not in db_url:
        connect_args["sslmode"] = "require"

    return create_engine(
        db_url,
        connect_args=connect_args,
        poolclass=NullPool if "neon.tech" in db_url else None,
        pool_pre_ping=True,
        future=True,
    )


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Ensure schema tables exist (useful for SQLite quickstart and tests)."""
    from app.models import entities  # noqa: F401

    Base.metadata.create_all(bind=engine)
