"""Tests for the dual-band ranking logic in src.ml.engine.rank."""

import polars as pl
import pytest

from src.ml.config import POPULAR_THRESHOLD
from src.ml.engine.rank import rank


def _make_search_df(vote_counts: list[int]) -> pl.DataFrame:
    """Builds a minimal search results DataFrame for rank() testing."""
    n = len(vote_counts)
    return pl.DataFrame(
        {
            "movie_id": list(range(1, n + 1)),
            "similarity": [0.9, 0.7, 0.5, 0.3][:n],
            "norm_bayesian_score": [0.8, 0.6, 0.4, 0.2][:n],
            "norm_vote_count": [1.0, 0.5, 0.3, 0.1][:n],
            "norm_popularity": [0.9, 0.7, 0.5, 0.2][:n],
            "norm_recency": [0.8, 0.6, 0.4, 0.2][:n],
            "vote_count": vote_counts,
        }
    )


class TestRank:
    """Tests for the rank() function."""

    def test_adds_final_score_column(self):
        """rank() should add a 'final_score' column to the DataFrame."""
        df = _make_search_df([5000, 200])
        result = rank(df)
        assert "final_score" in result.columns

    def test_result_is_sorted_descending(self):
        """Results should be sorted by 'final_score' in descending order."""
        df = _make_search_df([5000, 200, 50, 3000])
        result = rank(df)
        scores = result["final_score"].to_list()
        assert scores == sorted(scores, reverse=True)

    def test_standard_band_applied_to_popular_movies(self):
        """Movies above POPULAR_THRESHOLD should have a score computed with 5 signals."""
        # single popular movie
        df = pl.DataFrame(
            {
                "movie_id": [1],
                "similarity": [0.9],
                "norm_bayesian_score": [0.8],
                "norm_vote_count": [1.0],
                "norm_popularity": [0.9],
                "norm_recency": [0.8],
                "vote_count": [POPULAR_THRESHOLD + 1],
            }
        )
        result = rank(df)
        expected = 0.65 * 0.9 + 0.15 * 0.8 + 0.10 * 1.0 + 0.05 * 0.9 + 0.05 * 0.8
        assert result["final_score"][0] == pytest.approx(expected, rel=1e-5)

    def test_hidden_gem_band_applied_to_obscure_movies(self):
        """Movies below POPULAR_THRESHOLD should use the hidden-gem 3-signal formula."""
        df = pl.DataFrame(
            {
                "movie_id": [1],
                "similarity": [0.7],
                "norm_bayesian_score": [0.6],
                "norm_vote_count": [0.3],
                "norm_popularity": [0.2],
                "norm_recency": [0.1],
                "vote_count": [POPULAR_THRESHOLD - 1],
            }
        )
        result = rank(df)
        expected = 0.80 * 0.7 + 0.15 * 0.6 + 0.05 * 0.3
        assert result["final_score"][0] == pytest.approx(expected, rel=1e-5)

    def test_output_row_count_unchanged(self):
        """rank() should not add or remove rows."""
        df = _make_search_df([5000, 200, 50, 3000])
        result = rank(df)
        assert len(result) == len(df)

    def test_mixed_bands_both_computed(self):
        """A DataFrame with both popular and hidden-gem movies should handle both bands."""
        df = _make_search_df([5000, 50])  # one popular, one hidden gem
        result = rank(df)
        assert len(result) == 2
        assert "final_score" in result.columns
