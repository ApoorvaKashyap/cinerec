import pytest
from src.database.models import User, Rating
from unittest.mock import patch
from main import app
from src.app.deps import require_admin


@pytest.fixture
def override_require_admin():
    def _override():
        return User(id=1, name="Admin", email="admin@example.com", role="admin")

    app.dependency_overrides[require_admin] = _override
    yield
    app.dependency_overrides.pop(require_admin, None)


@patch("sqlalchemy.orm.Session.query")
def test_get_user_signup(mock_query, client, db_session, override_require_admin):
    from unittest.mock import MagicMock

    mock_result = MagicMock()
    mock_result.date = "2023-01-01"
    mock_result.count = 5
    mock_query.return_value.group_by.return_value.order_by.return_value.all.return_value = [
        mock_result
    ]
    response = client.get("/api/v1/admin/user-signup")
    assert response.status_code == 200
    assert response.json() == [{"date": "2023-01-01", "count": 5}]


@patch("sqlalchemy.orm.Session.query")
def test_get_monthly_growth(mock_query, client, db_session, override_require_admin):
    from unittest.mock import MagicMock
    import datetime

    mock_result_1 = MagicMock()
    mock_result_1.month = datetime.date(2023, 1, 1)
    mock_result_1.count = 5
    mock_result_2 = MagicMock()
    mock_result_2.month = datetime.date(2023, 2, 1)
    mock_result_2.count = 10
    mock_query.return_value.group_by.return_value.order_by.return_value.all.return_value = [
        mock_result_1,
        mock_result_2,
    ]
    response = client.get("/api/v1/admin/monthly-growth")
    assert response.status_code == 200
    assert "growth_rate" in response.json()


def test_get_churn_risk_profile(client, db_session, override_require_admin):
    response = client.get("/api/v1/admin/churn-profile")
    assert response.status_code == 200


def test_get_average_lifespan(client, db_session, override_require_admin):
    response = client.get("/api/v1/admin/average-lifespan")
    assert response.status_code == 200


def test_get_genre_distribution(client, db_session, override_require_admin):
    r = Rating(user_id=1, movie_id=1, rating_value=4.0, genre_tag="Action")
    db_session.add(r)
    db_session.commit()
    response = client.get("/api/v1/admin/genre-distribution")
    assert response.status_code == 200


def test_get_top_rated_genres(client, db_session, override_require_admin):
    response = client.get("/api/v1/admin/top-rated-genres")
    assert response.status_code == 200


@patch("src.routers.admin.get_raw_lf")
@patch("src.routers.admin._parquet_available", return_value=False)
def test_get_movie_details(mock_avail, mock_get_raw, client, override_require_admin):
    import polars as pl

    mock_get_raw.return_value = pl.LazyFrame(
        {"status": ["Released"], "overview": ["Test"]}
    )
    response = client.get("/api/v1/admin/movie-details")
    assert response.status_code == 200


@patch("src.routers.admin.get_raw_lf")
@patch("src.routers.admin.pl.scan_parquet")
@patch("src.routers.admin._parquet_available", return_value=True)
def test_get_movie_details_with_parquet(
    mock_avail, mock_scan, mock_get_raw, client, override_require_admin
):
    import polars as pl

    mock_get_raw.return_value = pl.LazyFrame(
        {"status": ["Released"], "overview": ["Test"]}
    )
    mock_scan.return_value = pl.LazyFrame(
        {
            "genres": ["Action", "Comedy"],
            "release_year": [1990, 2000],
            "vote_average": [8.0, 7.0],
            "vote_count": [500, 200],
            "title": ["A", "B"],
            "id": [1, 2],
            "bayesian_score": [8.5, 7.5],
        }
    )
    response = client.get("/api/v1/admin/movie-details")
    assert response.status_code == 200
