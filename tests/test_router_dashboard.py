import pytest
from src.database.models import User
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


@patch("src.routers.dashboard.get_top_rated")
def test_get_dashboard_recommendations_fallback(
    mock_get_top, override_get_current_user, db_session
):
    from src.routers.dashboard import get_dashboard_recommendations

    mock_get_top.return_value = [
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
    user = User(id=1, name="User", email="a@a.com", role="user")
    res = get_dashboard_recommendations(session=db_session, current_user=user)
    assert len(res) == 1


@patch("src.routers.dashboard.EMBEDDINGS_PATH")
@patch("src.routers.dashboard.get_movies_by_ids")
@patch("src.routers.dashboard.get_recommendations")
def test_get_dashboard_recommendations_ml(
    mock_get_recs, mock_get_movies, mock_path, override_get_current_user, db_session
):
    mock_path.exists.return_value = True
    from src.routers.dashboard import get_dashboard_recommendations
    from src.database.models import QuestionnaireResponse

    mock_get_movies.return_value = [
        {
            "id": 2,
            "title": "ML",
            "vote_average": 5.0,
            "vote_count": 10,
            "release_date": "2021",
            "runtime": 90,
            "overview": "",
            "tagline": "",
            "genres": "",
            "poster_url": "",
            "backdrop_url": "",
            "original_language": "en",
            "popularity": 2.0,
            "imdb_id": "",
        }
    ]
    mock_get_recs.return_value = [2]
    user = User(id=2, name="UserML", email="b@a.com", password_hash="h", role="user")
    db_session.add(user)
    db_session.commit()
    q_resp = QuestionnaireResponse(
        user_id=2, is_active=True, preference_text="Test", embedding_vector=[0.1] * 128
    )
    db_session.add(q_resp)
    db_session.commit()
    res = get_dashboard_recommendations(session=db_session, current_user=user)
    assert len(res) == 1
    assert res[0].title == "ML"


def test_get_watchlist(override_get_current_user, db_session):
    from src.routers.dashboard import get_watchlist

    user = User(id=1, name="User", email="a@a.com", role="user")
    res = get_watchlist(session=db_session, current_user=user)
    assert res == []


def test_get_watchlist_populated(override_get_current_user, db_session):
    from src.routers.dashboard import get_watchlist
    from src.database.models import Watchlist

    user = User(id=3, name="User3", email="w@a.com", password_hash="h", role="user")
    db_session.add(user)
    wl = Watchlist(user_id=3, movie_id=1)
    db_session.add(wl)
    db_session.commit()
    with patch("src.routers.dashboard.get_movies_by_ids") as mock_get:
        mock_get.return_value = [
            {
                "id": 1,
                "title": "Watch",
                "vote_average": 5.0,
                "vote_count": 10,
                "release_date": "2021",
                "runtime": 90,
                "overview": "",
                "tagline": "",
                "genres": "",
                "poster_url": "",
                "backdrop_url": "",
                "original_language": "en",
                "popularity": 2.0,
                "imdb_id": "",
            }
        ]
        res = get_watchlist(session=db_session, current_user=user)
        assert len(res) == 1


def test_get_recently_rated_populated(override_get_current_user, db_session):
    from src.routers.dashboard import get_recently_rated
    from src.database.models import Rating

    user = User(id=4, name="User4", email="r@a.com", password_hash="h", role="user")
    db_session.add(user)
    r = Rating(user_id=4, movie_id=2, rating_value=5.0)
    db_session.add(r)
    db_session.commit()
    with patch("src.routers.dashboard.get_movies_by_ids") as mock_get:
        mock_get.return_value = [
            {
                "id": 2,
                "title": "Rate",
                "vote_average": 5.0,
                "vote_count": 10,
                "release_date": "2021",
                "runtime": 90,
                "overview": "",
                "tagline": "",
                "genres": "",
                "poster_url": "",
                "backdrop_url": "",
                "original_language": "en",
                "popularity": 2.0,
                "imdb_id": "",
            }
        ]
        res = get_recently_rated(session=db_session, current_user=user)
        assert len(res) == 1


def test_get_stats(override_get_current_user, db_session):
    from src.routers.dashboard import get_recently_rated

    user = User(id=1, name="User", email="a@a.com", role="user")
    res = get_recently_rated(session=db_session, current_user=user)
    assert res == []


def test_get_stats(override_get_current_user, db_session):
    from src.routers.dashboard import get_stats
    import uuid
    import random

    user = User(
        id=random.randint(1000, 9999),
        name="UserStats",
        email=f"{uuid.uuid4()}@a.com",
        password_hash="h",
        role="user",
    )
    db_session.add(user)
    db_session.commit()
    res = get_stats(session=db_session, current_user=user)
    assert res.movies_watched_this_month == 0
