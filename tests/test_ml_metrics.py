"""Tests for evaluation metric helpers in src.ml.evaluation.metrics."""

import math

import pytest

from src.ml.evaluation.metrics import (
    _average_liked_embeddings,
    _ndcg,
)


class TestNdcg:
    """Tests for the _ndcg() scalar helper."""

    def test_hit_at_rank_1_returns_max_score(self):
        """A hit at rank 1 gives the maximum NDCG score: 1 / log2(2) = 1.0."""
        assert _ndcg(hit=True, rank=1) == pytest.approx(1.0)

    def test_miss_returns_zero(self):
        """A non-hit at any rank should return 0.0."""
        assert _ndcg(hit=False, rank=1) == 0.0
        assert _ndcg(hit=False, rank=5) == 0.0
        assert _ndcg(hit=False, rank=10) == 0.0

    def test_hit_at_rank_2(self):
        """A hit at rank 2 should return 1 / log2(3)."""
        expected = 1.0 / math.log2(3)
        assert _ndcg(hit=True, rank=2) == pytest.approx(expected)

    def test_higher_rank_gives_lower_score(self):
        """NDCG score should decrease as the rank number increases."""
        scores = [_ndcg(hit=True, rank=r) for r in [1, 2, 5, 10]]
        assert scores == sorted(scores, reverse=True)

    def test_ndcg_at_rank_10(self):
        """Verify formula correctness at rank 10: 1 / log2(11)."""
        expected = 1.0 / math.log2(11)
        assert _ndcg(hit=True, rank=10) == pytest.approx(expected)


class TestAverageLikedEmbeddings:
    """Tests for the _average_liked_embeddings() helper."""

    def test_single_movie_returns_its_vector(self):
        """Averaging a single embedding should return that same vector."""
        embeddings_index = {1: [1.0, 2.0, 3.0]}
        result = _average_liked_embeddings([1], embeddings_index)
        assert result == pytest.approx([1.0, 2.0, 3.0])

    def test_two_movies_averaged_correctly(self):
        """The mean of two 3-dim vectors should be computed element-wise."""
        embeddings_index = {
            1: [1.0, 0.0, 2.0],
            2: [3.0, 4.0, 0.0],
        }
        result = _average_liked_embeddings([1, 2], embeddings_index)
        assert result == pytest.approx([2.0, 2.0, 1.0])

    def test_unknown_ids_are_ignored(self):
        """Movie IDs not present in the index should be silently skipped."""
        embeddings_index = {1: [1.0, 2.0, 3.0]}
        result = _average_liked_embeddings([1, 999], embeddings_index)
        # Only ID 1 is known, so the average is just its vector
        assert result == pytest.approx([1.0, 2.0, 3.0])

    def test_all_unknown_ids_returns_none(self):
        """If none of the movie IDs are in the index, None should be returned."""
        embeddings_index = {1: [1.0, 2.0, 3.0]}
        result = _average_liked_embeddings([999, 1000], embeddings_index)
        assert result is None

    def test_empty_liked_list_returns_none(self):
        """An empty liked_movie_ids list should return None."""
        embeddings_index = {1: [1.0, 2.0, 3.0]}
        result = _average_liked_embeddings([], embeddings_index)
        assert result is None

    def test_result_length_matches_embedding_dim(self):
        """The averaged vector should have the same dimension as the source embeddings."""
        dim = 8
        embeddings_index = {
            1: [float(i) for i in range(dim)],
            2: [float(dim - i) for i in range(dim)],
        }
        result = _average_liked_embeddings([1, 2], embeddings_index)
        assert result is not None
        assert len(result) == dim
