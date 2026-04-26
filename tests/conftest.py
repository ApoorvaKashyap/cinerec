"""Shared pytest fixtures for the CineRec test suite."""

import numpy as np
import polars as pl
import pytest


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
