"""Optional persistence for fraud risk assessments.

Configure STORAGE_BACKEND to enable persistence. Supported backends:
- postgres: PostgreSQL via SQLAlchemy and POSTGRES_URL.
- mongodb: MongoDB via PyMongo and MONGODB_URI.
- cloudsql: PostgreSQL on Google Cloud SQL via Cloud SQL Python Connector.

Only assessment metadata is persisted by default; raw transaction features are
intentionally excluded to reduce sensitive-data retention.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Mapping

logger = logging.getLogger(__name__)
SUPPORTED_BACKENDS = {"postgres", "mongodb", "cloudsql"}


def get_storage_backend() -> str | None:
    """Return the configured backend, or None when persistence is disabled."""
    backend = os.getenv("STORAGE_BACKEND", "").strip().lower()
    if not backend:
        return None
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported STORAGE_BACKEND {backend!r}; expected one of "
            f"{', '.join(sorted(SUPPORTED_BACKENDS))}."
        )
    return backend


def _assessment_document(
    assessment: Mapping[str, Any], metadata: Mapping[str, Any] | None
) -> dict:
    """Build a privacy-conscious, JSON-serializable assessment record."""
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "assessment": dict(assessment),
        "metadata": dict(metadata or {}),
    }


@lru_cache(maxsize=1)
def _postgres_engine():
    from sqlalchemy import create_engine

    url = os.getenv("POSTGRES_URL")
    if not url:
        raise RuntimeError("POSTGRES_URL is required when STORAGE_BACKEND=postgres.")
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)


@lru_cache(maxsize=1)
def _cloudsql_resources():
    from google.cloud.sql.connector import Connector
    from sqlalchemy import create_engine

    instance = os.getenv("CLOUD_SQL_INSTANCE")
    database = os.getenv("CLOUD_SQL_DATABASE")
    user = os.getenv("CLOUD_SQL_USER")
    password = os.getenv("CLOUD_SQL_PASSWORD")
    if not all((instance, database, user, password)):
        raise RuntimeError(
            "CLOUD_SQL_INSTANCE, CLOUD_SQL_DATABASE, CLOUD_SQL_USER and "
            "CLOUD_SQL_PASSWORD are required when STORAGE_BACKEND=cloudsql."
        )
    driver = os.getenv("CLOUD_SQL_DRIVER", "pg8000")
    if driver != "pg8000":
        raise ValueError("CLOUD_SQL_DRIVER currently supports only 'pg8000'.")
    connector = Connector()
    engine = create_engine(
        "postgresql+pg8000://",
        creator=lambda: connector.connect(
            instance, driver, user=user, password=password, db=database
        ),
        pool_pre_ping=True,
        pool_recycle=1800,
    )
    return engine, connector


@lru_cache(maxsize=4)
def _ensure_sql_schema(engine) -> None:
    from sqlalchemy import JSON, Column, Integer, MetaData, String, Table

    metadata = MetaData()
    table = Table(
        "fraud_risk_assessments",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("created_at", String(40), nullable=False),
        Column("assessment", JSON, nullable=False),
        Column("metadata", JSON, nullable=False),
    )
    metadata.create_all(engine, tables=[table], checkfirst=True)


@lru_cache(maxsize=1)
def _mongo_client():
    from pymongo import MongoClient

    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise RuntimeError("MONGODB_URI is required when STORAGE_BACKEND=mongodb.")
    return MongoClient(
        uri,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
        socketTimeoutMS=10000,
        maxPoolSize=20,
    )


def _save_sql(engine, document: Mapping[str, Any]) -> None:
    from sqlalchemy import JSON, Column, Integer, MetaData, String, Table, insert

    metadata = MetaData()
    table = Table(
        "fraud_risk_assessments", metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("created_at", String(40), nullable=False),
        Column("assessment", JSON, nullable=False),
        Column("metadata", JSON, nullable=False),
    )
    _ensure_sql_schema(engine)
    with engine.begin() as connection:
        connection.execute(insert(table).values(**document))


def save_assessment(
    assessment: Mapping[str, Any], metadata: Mapping[str, Any] | None = None
) -> bool:
    """Persist an assessment when configured; return False when disabled."""
    backend = get_storage_backend()
    if backend is None:
        return False

    document = _assessment_document(assessment, metadata)
    if backend == "mongodb":
        database = os.getenv("MONGODB_DATABASE")
        if not database:
            raise RuntimeError("MONGODB_DATABASE is required when STORAGE_BACKEND=mongodb.")
        collection = os.getenv("MONGODB_COLLECTION", "fraud_risk_assessments")
        _mongo_client()[database][collection].insert_one(document)
        return True

    if backend == "postgres":
        engine = _postgres_engine()
    else:
        engine, _connector = _cloudsql_resources()
    _save_sql(engine, document)
    return True
