import pytest
from src.database.models import User, Watchlist
from unittest.mock import patch
from main import app
from src.app.deps import get_current_user


@pytest.fixture
def override_get_current_user():
    def _override():
        return User(id=1, name="User", email="user@example.com", role="user")

    app.dependency_overrides[get_current_user] = _override
    yield
    app.dependency_overrides.pop(get_current_user, None)


@patch("src.routers.watchlist.get_lazy_frame")
def test_add_to_watchlist(mock_get_lf, client, db_session, override_get_current_user):
    import polars as pl
    from unittest.mock import MagicMock

    mock_queue = MagicMock()
    app.state.queue = mock_queue
    mock_get_lf.return_value = pl.LazyFrame({"id": [1]})

    response = client.post("/api/v1/watchlist/1")
    assert response.status_code == 201
    assert response.json()["movie_id"] == 1


def test_get_watchlist(client, db_session, override_get_current_user):
    w = Watchlist(user_id=1, movie_id=1)
    db_session.add(w)
    db_session.commit()
    with patch("src.routers.watchlist.get_movies_by_ids") as mock_get_movies:
        mock_get_movies.return_value = [
            {
                "id": 1,
                "title": "A",
                "vote_average": 4.0,
                "vote_count": 1,
                "release_date": "2020",
                "runtime": 120,
                "overview": "",
                "tagline": "",
                "genres": "",
                "poster_url": "",
                "backdrop_url": "",
                "original_language": "en",
                "popularity": 1.0,
                "imdb_id": "",
            }
        ]
        response = client.get("/api/v1/watchlist/")
        assert response.status_code == 200
        assert len(response.json()) >= 1


def test_check_watchlist(client, db_session, override_get_current_user):
    w = Watchlist(user_id=1, movie_id=1)
    db_session.add(w)
    db_session.commit()
    response = client.get("/api/v1/watchlist/check/1")
    assert response.status_code == 200
    assert response.json()["added"] == True


def test_remove_from_watchlist(client, db_session, override_get_current_user):
    w = Watchlist(user_id=1, movie_id=1)
    db_session.add(w)
    db_session.commit()
    response = client.delete("/api/v1/watchlist/1")
    assert response.status_code == 204
