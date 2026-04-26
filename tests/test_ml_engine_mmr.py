"""Tests for the MMR re-ranking logic in src.ml.engine.mmr."""

import numpy as np
import polars as pl

from src.ml.engine.mmr import mmr_rerank


def _make_mmr_df(n: int, seed: int = 42) -> pl.DataFrame:
    """Creates a DataFrame with n rows suitable for mmr_rerank() input."""
    rng = np.random.default_rng(seed)
    embeddings = [rng.random(384).tolist() for _ in range(n)]
    return pl.DataFrame(
        {
            "movie_id": list(range(1, n + 1)),
            "final_score": rng.random(n).tolist(),
            "embedding_vector": embeddings,
        }
    )


class TestMmrRerank:
    """Tests for the mmr_rerank() function."""

    def test_returns_correct_number_of_rows(self, user_vector):
        """mmr_rerank() should return exactly k rows when enough candidates exist."""
        df = _make_mmr_df(n=50)
        k = 10
        result = mmr_rerank(df, user_vector, k=k)
        assert len(result) == k

    def test_drops_embedding_vector_column(self, user_vector):
        """The output should NOT contain the 'embedding_vector' column."""
        df = _make_mmr_df(n=50)
        result = mmr_rerank(df, user_vector, k=5)
        assert "embedding_vector" not in result.columns

    def test_returns_polars_dataframe(self, user_vector):
        """The return type should be a Polars DataFrame."""
        df = _make_mmr_df(n=30)
        result = mmr_rerank(df, user_vector, k=5)
        assert isinstance(result, pl.DataFrame)

    def test_result_contains_movie_id_column(self, user_vector):
        """The result should retain the 'movie_id' column."""
        df = _make_mmr_df(n=30)
        result = mmr_rerank(df, user_vector, k=5)
        assert "movie_id" in result.columns

    def test_fewer_candidates_than_k(self, user_vector):
        """When fewer candidates exist than k, return all available candidates."""
        n = 5
        k = 15
        df = _make_mmr_df(n=n)
        result = mmr_rerank(df, user_vector, k=k)
        assert len(result) == n

    def test_zero_user_vector_does_not_crash(self):
        """A zero user vector should not cause a division-by-zero crash."""
        df = _make_mmr_df(n=30)
        zero_vector = [0.0] * 384
        result = mmr_rerank(df, zero_vector, k=5)
        assert isinstance(result, pl.DataFrame)
        assert len(result) == 5

    def test_selected_movie_ids_are_unique(self, user_vector):
        """All selected movie IDs in the result should be unique (no duplicates)."""
        df = _make_mmr_df(n=50)
        result = mmr_rerank(df, user_vector, k=15)
        movie_ids = result["movie_id"].to_list()
        assert len(movie_ids) == len(set(movie_ids))

    def test_selected_movies_come_from_candidate_pool(self, user_vector):
        """Every movie in the result must originate from the input DataFrame."""
        df = _make_mmr_df(n=50)
        all_ids = set(df["movie_id"].to_list())
        result = mmr_rerank(df, user_vector, k=10)
        result_ids = set(result["movie_id"].to_list())
        assert result_ids.issubset(all_ids)

    def test_single_candidate_returns_one_row(self, user_vector):
        """With only one candidate, the result should be a single-row DataFrame."""
        df = _make_mmr_df(n=1)
        result = mmr_rerank(df, user_vector, k=5)
        assert len(result) == 1
