"""Tests for ML pipeline components."""

from unittest.mock import MagicMock, patch
import pytest
import polars as pl
import numpy as np

from src.ml.pipeline.build import build_pipeline
from src.ml.pipeline.embed import generate_embeddings
from src.ml.pipeline.filter import filter_catalog
from src.ml.pipeline.score import compute_scores


@pytest.fixture
def mock_df():
    return pl.DataFrame(
        {
            "id": [1, 2, 3],
            "title": ["A", "B", "C"],
            "vote_count": [1000, 100, 10],
            "vote_average": [9.0, 7.0, 5.0],
            "popularity": [3.0, 2.0, 1.0],
            "release_date": ["2020-01-01", "2010-01-01", "2000-01-01"],
            "combined_text": ["text 1", "text 2", "text 3"],
            "profile_text": ["profile 1", "profile 2", "profile 3"],
            "status": ["Released", "Released", "Released"],
            "adult": [False, False, False],
            "overview": ["overview", "overview", "overview"],
            "genres": ["Action", "Action", "Action"],
            "runtime": [120, 120, 120],
            "norm_bayesian_score": [0.5, 0.6, 0.7],
            "norm_vote_count": [0.5, 0.6, 0.7],
            "norm_popularity": [0.5, 0.6, 0.7],
            "norm_recency": [0.5, 0.6, 0.7],
        }
    )


@patch("src.ml.pipeline.build.filter_catalog")
@patch("src.ml.pipeline.build.generate_profile_texts")
@patch("src.ml.pipeline.build.compute_scores")
@patch("src.ml.pipeline.build.generate_embeddings")
def test_build_pipeline(mock_embed, mock_score, mock_text, mock_filter):
    mock_filter.return_value = 100
    res = build_pipeline()

    assert res["catalog_size"] == 100
    assert "build_duration_seconds" in res
    mock_filter.assert_called_once()
    mock_text.assert_called_once()
    mock_score.assert_called_once()
    mock_embed.assert_called_once()


@patch("src.ml.pipeline.filter.TMDB_PARQUET", "dummy.parquet")
@patch("src.ml.pipeline.filter.MOVIES_FILTERED_PATH", "dummy_out.parquet")
@patch("src.ml.pipeline.filter.pl.scan_parquet")
@patch("src.ml.pipeline.filter.pl.LazyFrame.sink_parquet")
def test_filter_catalog(mock_sink, mock_scan, mock_df):
    mock_scan.return_value = mock_df.lazy()

    with patch("src.ml.pipeline.filter.MIN_VOTE_COUNT", 50):
        # Movie 3 has vote_count 10, so it gets dropped. Result len = 2.
        res = filter_catalog()
        assert res == 2
        mock_sink.assert_called_once()


@patch("src.ml.pipeline.score.pl.scan_parquet")
def test_compute_scores(mock_scan, mock_df):
    mock_scan.return_value = mock_df.lazy()

    with patch("src.ml.pipeline.score.pl.LazyFrame.sink_parquet") as mock_sink:
        compute_scores()

        mock_sink.assert_called_once()


@patch("src.ml.pipeline.embed.MOVIES_FILTERED_PATH")
@patch("src.ml.pipeline.embed.EMBEDDINGS_PATH")
@patch("src.ml.pipeline.embed.pl.read_parquet")
@patch("src.ml.pipeline.embed.SentenceTransformer")
def test_generate_embeddings(
    mock_transformer, mock_read_parquet, mock_emb_path, mock_mov_path, mock_df
):
    mock_read_parquet.return_value = mock_df

    # Setup mock paths to return MagicMocks that simulate Path objects
    mock_emb_path.with_suffix.return_value = MagicMock()
    mock_emb_path.exists.return_value = False

    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    mock_transformer.return_value = mock_model

    with patch("src.ml.pipeline.embed.pl.DataFrame.write_parquet") as mock_write:
        generate_embeddings()

        mock_write.assert_called_once()
