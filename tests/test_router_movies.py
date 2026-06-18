"""Tests for movies router."""

import polars as pl
import pytest
from unittest.mock import patch


@pytest.fixture(autouse=True)
def mock_movies_data():
    mock_lf = pl.LazyFrame(
        {
            "id": [1, 2, 3],
            "title": ["Action Movie", "Comedy Movie", "Test Movie"],
            "genres": ["Action", "Comedy", "Action,Comedy"],
            "poster_path": ["/path1.jpg", "/path2.jpg", "/path3.jpg"],
            "release_date": ["2023-01-01", "2023-02-01", "2023-03-01"],
            "vote_average": [8.0, 7.5, 9.0],
            "popularity": [100.0, 80.0, 120.0],
            "adult": [False, False, False],
        }
    )

    with (
        patch("src.routers.movies._lf", mock_lf),
        patch("src.routers.movies._genres", ["Action", "Comedy"]),
    ):
        yield


def test_search_movies(client):
    with patch("src.routers.movies.fuzzy_match_score") as mock_score:
        mock_score.return_value = pl.Series([0.9, 0.1, 0.5])
        response = client.get("/api/v1/movies/search?movie_name=Action")
        assert response.status_code == 200
        data = response.json()
        assert len(data) > 0
        assert data[0]["title"] == "Action Movie"


def test_get_all_genres(client):
    response = client.get("/api/v1/movies/genres")
    assert response.status_code == 200
    assert response.json() == ["Action", "Comedy"]


def test_get_genre_top(client):
    response = client.get("/api/v1/movies/genre-top/Action")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    titles = [m["title"] for m in data]
    assert "Action Movie" in titles
    assert "Test Movie" in titles


def test_get_popular(client):
    response = client.get("/api/v1/movies/popular")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 3
    assert data[0]["title"] == "Test Movie"  # Highest popularity


def test_get_movie(client):
    response = client.get("/api/v1/movies/1")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == 1
    assert data["title"] == "Action Movie"


def test_get_movie_not_found(client):
    response = client.get("/api/v1/movies/999")
    assert response.status_code == 404


def test_fetch_all(client):
    response = client.get("/api/v1/movies/")
    assert response.status_code == 200
    data = response.json()
    assert "Action" in data
    assert "Comedy" in data
    assert len(data["Action"]) == 2
    assert len(data["Comedy"]) == 2


def test_search_data(client):
    response = client.get("/api/v1/movies/search_data")
    assert response.status_code == 200
    data = response.json()
    assert len(data) > 0
    assert "movie_title" in data[0]


def test_search_movies_empty(client):
    response = client.get("/api/v1/movies/search?movie_name=")
    assert response.status_code == 422


@patch("src.routers.movies._lf")
def test_movies_exceptions(mock_lf, client):
    # Make _lf methods raise an Exception
    mock_lf.select.side_effect = Exception("Test Exception")
    mock_lf.with_columns.side_effect = Exception("Test Exception")
    mock_lf.filter.side_effect = Exception("Test Exception")

    # Test each endpoint's exception handling
    assert client.get("/api/v1/movies/search_data").status_code == 500
    assert client.get("/api/v1/movies/search?movie_name=Test").status_code == 500
    assert client.get("/api/v1/movies/genre-top/Action").status_code == 500
    assert client.get("/api/v1/movies/popular").status_code == 500
    assert client.get("/api/v1/movies/?page=1").status_code == 500
    assert client.get("/api/v1/movies/1").status_code == 500

    # Also test /genres which uses _genres global variable
    with patch(
        "src.routers.movies._genres", None
    ):  # this might not raise an exception, let's see. Wait, actually returning None might not raise an exception.
        pass

    # Let's patch logger.error in get_genres or something?
    # Actually, if we just want to trigger the except block in get_genres, it might be hard because it's just `return _genres`.
    # The easiest way is to mock an exception inside the try block, but there are no function calls!
    # It just says `return _genres`. Wait, returning a global variable won't raise an Exception!
    # I guess I can't easily hit the except block in get_genres without somehow making Python throw an error.
