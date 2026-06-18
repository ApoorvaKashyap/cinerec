"""Tests for movie database functions."""

from unittest.mock import patch
import pytest
import polars as pl
from src.database.movies import (
    get_movies_by_ids,
    get_top_rated,
    search_movies,
    get_movies_by_genre,
    get_all_genres,
    get_lazy_frame,
    get_raw_lf,
)

# Mock movie data
MOCK_MOVIES = [
    {
        "id": 1,
        "title": "Movie 1",
        "vote_average": 8.5,
        "vote_count": 2000,
        "release_date": "2020-01-01",
        "runtime": 120,
        "overview": "Overview 1",
        "tagline": "Tagline 1",
        "genres": "Action, Comedy",
        "poster_path": "/poster1.jpg",
        "backdrop_path": "/backdrop1.jpg",
        "original_language": "en",
        "popularity": 100.0,
        "imdb_id": "tt1",
    },
    {
        "id": 2,
        "title": "Movie 2",
        "vote_average": 7.0,
        "vote_count": 500,
        "release_date": "2021-01-01",
        "runtime": 90,
        "overview": "Overview 2",
        "tagline": "Tagline 2",
        "genres": "Drama",
        "poster_path": None,
        "backdrop_path": None,
        "original_language": "en",
        "popularity": 50.0,
        "imdb_id": "tt2",
    },
    {
        "id": 3,
        "title": "Another Action",
        "vote_average": 9.0,
        "vote_count": 1500,
        "release_date": "2022-01-01",
        "runtime": 110,
        "overview": "Overview 3",
        "tagline": "Tagline 3",
        "genres": "Action",
        "poster_path": "/poster3.jpg",
        "backdrop_path": "/backdrop3.jpg",
        "original_language": "en",
        "popularity": 150.0,
        "imdb_id": "tt3",
    },
]


@pytest.fixture
def mock_get_lazy_frame():
    df = pl.DataFrame(MOCK_MOVIES)
    with patch("src.database.movies.get_lazy_frame", return_value=df.lazy()) as mock:
        yield mock


@pytest.fixture
def mock_get_raw_lf():
    df = pl.DataFrame(MOCK_MOVIES)
    with patch("src.database.movies.get_raw_lf", return_value=df.lazy()) as mock:
        yield mock


@patch("src.database.movies.MOVIES_FILTERED_PATH")
def test_get_lazy_frame_not_found(mock_path):
    mock_path.exists.return_value = False
    with pytest.raises(FileNotFoundError):
        get_lazy_frame()


@patch("src.database.movies.Path.exists", return_value=False)
def test_get_raw_lf_not_found(mock_exists):
    with pytest.raises(FileNotFoundError):
        get_raw_lf()


def test_get_movies_by_ids(mock_get_lazy_frame):
    movies = get_movies_by_ids([3, 1])
    assert len(movies) == 2
    assert movies[0]["id"] == 3
    assert movies[1]["id"] == 1
    # Check poster formatting
    assert movies[1]["poster_url"] == "https://image.tmdb.org/t/p/w500/poster1.jpg"
    assert movies[0]["backdrop_url"] == "https://image.tmdb.org/t/p/w500/backdrop3.jpg"


def test_get_top_rated(mock_get_lazy_frame):
    movies = get_top_rated(limit=10)
    assert len(movies) == 2  # Only those with vote_count > 1000
    assert movies[0]["id"] == 3  # 9.0 average
    assert movies[1]["id"] == 1  # 8.5 average


def test_search_movies(mock_get_lazy_frame):
    movies = search_movies("movie")
    assert len(movies) == 2
    # sorted by popularity desc
    assert movies[0]["id"] == 1  # pop 100
    assert movies[1]["id"] == 2  # pop 50


def test_get_movies_by_genre(mock_get_lazy_frame):
    movies = get_movies_by_genre("action")
    assert len(movies) == 2
    assert movies[0]["id"] == 3  # pop 150
    assert movies[1]["id"] == 1  # pop 100


@patch("src.database.movies.TMDB_PARQUET")
def test_get_all_genres(mock_path, mock_get_lazy_frame):
    mock_path.exists.return_value = True
    genres = get_all_genres()
    assert genres == ["action", "comedy", "drama"]


@patch("src.database.movies.TMDB_PARQUET")
def test_get_all_genres_no_file(mock_path):
    mock_path.exists.return_value = False
    genres = get_all_genres()
    assert genres == []
