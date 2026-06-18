"""Shared pytest fixtures for the CineRec test suite."""

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.dialects.postgresql import JSONB, ARRAY
from sqlalchemy.pool import StaticPool


# Setup SQLite to handle Postgres types
@compiles(JSONB, "sqlite")
def compile_jsonb(type_, compiler, **kw):
    return "JSON"


@compiles(ARRAY, "sqlite")
def compile_array(type_, compiler, **kw):
    return "JSON"


import sqlite3
import json

sqlite3.register_adapter(list, lambda l: json.dumps(l))
sqlite3.register_adapter(dict, lambda d: json.dumps(d))


# Mock database at module level to prevent import errors
@pytest.fixture(scope="session", autouse=True)
def mock_database_engine():
    """Mock the database engine to prevent connection errors during imports."""
    mock_psycopg = MagicMock()
    mock_psycopg.__version__ = "3.1.9"
    with patch.dict(
        sys.modules,
        {
            "psycopg": mock_psycopg,
            "psycopg.errors": MagicMock(),
            "psycopg.adapt": MagicMock(),
            "psycopg.types": MagicMock(),
            "psycopg.types.json": MagicMock(),
        },
    ):
        yield


@pytest.fixture(scope="session")
def engine():
    """Creates an in-memory SQLite engine for testing."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    from src.database.models import Base

    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def db_session(engine):
    """Provides a functional database session for testing."""
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection)

    yield session

    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def mock_db_session():
    """Provides a mocked database session for testing."""
    return MagicMock()


@pytest.fixture
def client(db_session):
    """Provides a TestClient for the FastAPI app."""
    with patch("main.create_db_and_tables"):
        from main import app
        from src.database.connection import get_session

        def override_get_session():
            yield db_session

        app.dependency_overrides[get_session] = override_get_session
        with patch("main.load_embeddings"):
            with TestClient(app) as test_client:
                yield test_client
        app.dependency_overrides.clear()


@pytest.fixture
def sample_ranked_df() -> pl.DataFrame:
    """Returns a minimal DataFrame mimicking the output of cosine_search().

    Includes all columns consumed by rank() and mmr_rerank().
    """
    rng = np.random.default_rng(42)
    n = 10
    embeddings = [rng.random(384).tolist() for _ in range(n)]

    return pl.DataFrame(
        {
            "movie_id": list(range(1, n + 1)),
            "similarity": rng.random(n).tolist(),
            "norm_bayesian_score": rng.random(n).tolist(),
            "norm_vote_count": rng.random(n).tolist(),
            "norm_popularity": rng.random(n).tolist(),
            "norm_recency": rng.random(n).tolist(),
            # Mix of standard-band and hidden-gem movies
            "vote_count": [5000, 200, 800, 50, 2000, 150, 3000, 90, 1200, 400],
            "final_score": rng.random(n).tolist(),
            "embedding_vector": embeddings,
        }
    )


@pytest.fixture
def user_vector() -> list[float]:
    """Returns a deterministic 384-dim user preference vector."""
    rng = np.random.default_rng(7)
    return rng.random(384).tolist()
